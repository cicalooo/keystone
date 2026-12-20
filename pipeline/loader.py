"""High-level keystone pipeline facade uniting llama.cpp, Berth, and bundled ComfyUI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

from .berth import BerthClient, ensure_berth_stack, write_berth_toml
from .comfy_client import ComfyAPIClient, EventHandler
from .config import (
    ATTENTION_PRESETS,
    CACHE_PRESETS,
    H3GenerationRequest,
    H3ImageGenerationRequest,
    Krea2GenerationRequest,
    MossImageGenerationRequest,
    PipelineConfig,
    discover_local_models,
    load_pipeline_config,
    refmods_dir,
    save_pipeline_config,
    write_comfy_extra_model_paths,
)
from .h3_image_workflow import build_h3_image_workflow
from .h3_workflow import build_h3_workflow, validate_workflow_against_object_info
from .krea2_workflow import KREA2_EDIT_PROFILES, build_krea2_workflow
from .moss_workflow import build_moss_workflow as _build_moss_workflow_graph
from .reference_cluster import enabled_members
from .refmod_workflow import build_refmod_workflow
from .prefetch import resolve_component_paths, schedule_prefetch
from .stacks import (
    evaluate_stack_readiness,
    get_active_stack,
    get_stack,
    load_stacks,
    save_stacks,
    stacks_file_path,
)
from .vision_llm import (
    H3_IMAGE_PROMPT_PRESETS,
    KREA2_PROMPT_PRESETS,
    MOSS_IMAGE_PROMPT_PRESETS,
    PROMPT_PRESETS,
    VisionLLMClient,
    load_vision_llm,
)


class KeystonePipeline:
    """Facade for the standalone keystone multimodal chat-to-video pipeline."""

    def __init__(
        self,
        config: PipelineConfig,
        berth: BerthClient,
        llm: VisionLLMClient,
        comfy: ComfyAPIClient,
    ) -> None:
        self.config = config
        self.berth = berth
        self.llm = llm
        self.comfy = comfy
        self.stacks: list[dict[str, Any]] = load_stacks(config, config.discovered_models)
        # While the LLM writes the prompt, pull the render's weights into page cache.
        self.llm.on_ready = lambda modality: self.prefetch_comfy_weights(modality)

    async def start(self) -> None:
        await self.comfy.start_ws_listener()

    async def close(self) -> None:
        await self.comfy.close()
        await self.berth.close()

    def subscribe_events(self, handler: EventHandler) -> None:
        self.comfy.add_event_handler(handler)

    # ------------------------------------------------------------ page-cache prefetch

    def prefetch_floor_gib(self) -> float:
        """RAM that must stay available after a prefetch: 25% of host RAM, at least 12 GiB."""
        from .berth import read_ram_telemetry

        total = float(read_ram_telemetry().get("total_gb") or 64.0)
        return max(12.0, round(total * 0.25, 1))

    def comfy_model_roots(self) -> list[str]:
        roots = list(self.config.model_stores.comfy_model_dirs or [])
        local = Path(self.config.comfy.comfy_root) / "models"
        if str(local) not in roots:
            roots.append(str(local))
        return roots

    def active_comfy_weight_files(self, modality: str | None = None) -> list[Path]:
        stack = get_active_stack(self.config, self.stacks, modality=modality or self.config.active_modality)
        comps = dict((stack or {}).get("components") or {})
        if (stack or {}).get("adapter") == "minimax_h3":
            comps.setdefault("unet", self.config.comfy.default_unet)
            comps.setdefault("clip", self.config.comfy.default_clip)
            comps.setdefault("video_vae", self.config.comfy.default_video_vae)
            comps.setdefault("audio_vae", self.config.comfy.default_audio_vae)
        return resolve_component_paths(comps, self.comfy_model_roots())

    def llm_weight_files(self) -> list[Path]:
        out: list[Path] = []
        candidates: list[str] = [self.config.llm.active_model_path(), self.config.llm.mmproj_path]
        if self.config.llm.is_basalt():
            from .basalt_meta import inspect_basalt

            # A MoE pack can hold a 20 GiB n-gram table that the engine reads from disk.
            pack = inspect_basalt(self.config.llm.basalt_model_path)
            candidates = [] if pack.moe else [pack.path]
        elif self.config.llm.is_llamacpp():
            from .berth import _active_llamacpp_draft_path, _llamacpp_shard_paths

            candidates = [str(sp) for sp in _llamacpp_shard_paths(self.config.llm.model_path)] + candidates
            draft_pool = [
                d["path"] for d in (self.config.discovered_models.get("draft_gguf_items") or []) if d.get("path")
            ]
            # Warm exactly the drafter llama-server will load (none when this build can't run it).
            if draft := _active_llamacpp_draft_path(self.config.llm, candidate_drafts=draft_pool):
                candidates.append(draft)
        for raw in candidates:
            if raw and Path(raw).is_file():
                p = Path(raw)
                if p not in out:
                    out.append(p)
        return out

    def _prefetch(self, paths: list[Path], label: str) -> None:
        comfy = self.config.comfy
        if not comfy.prefetch_weights:
            return
        schedule_prefetch(paths, floor_gib=self.prefetch_floor_gib(), label=label,
                          max_gib=float(comfy.prefetch_max_gib))

    def prefetch_comfy_weights(self, modality: str | None = None) -> None:
        """Warm the next render's weights while the LLM holds the GPU."""
        self._prefetch(self.active_comfy_weight_files(modality), "ComfyUI stack")

    def prefetch_llm_weights(self) -> None:
        """Warm the GGUF + mmproj after a render so the next chat turn loads from RAM."""
        self._prefetch(self.llm_weight_files(), "LLM")

    def refresh_models(self) -> dict[str, Any]:
        discovered = discover_local_models(
            Path(self.config.comfy.comfy_root),
            model_stores=self.config.model_stores,
            llm_config=self.config.llm,
        )
        self.config.discovered_models = discovered
        self.stacks = load_stacks(self.config, discovered)
        return discovered

    def get_stacks_with_readiness(self) -> list[dict[str, Any]]:
        disc = self.config.discovered_models or {}
        out: list[dict[str, Any]] = []
        for st in self.stacks:
            item = dict(st)
            item["readiness"] = evaluate_stack_readiness(st, disc)
            out.append(item)
        return out

    def save_stacks(self, stacks: list[dict[str, Any]]) -> Path:
        self.stacks = list(stacks)
        return save_stacks(self.config, self.stacks)

    def sync_extra_model_paths(self) -> Path:
        return write_comfy_extra_model_paths(
            self.config.model_stores.comfy_model_dirs,
            self.config.comfy.extra_model_paths_file,
            refmods_root=refmods_dir(self.config.state_dir),
        )

    def save_config(self) -> Path:
        return save_pipeline_config(self.config)

    def reset_to_defaults(self) -> PipelineConfig:
        """Reset config.json and stacks.json to fresh defaults while preserving model files."""
        cfg_path = Path(self.config.config_path).expanduser()
        state_dir = str(Path(self.config.state_dir).expanduser())
        comfy_root = str(self.config.comfy.comfy_root)
        host = str(self.config.host or "127.0.0.1")
        port = int(self.config.port or 8190)

        for p in (cfg_path, stacks_file_path(self.config)):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

        seed_cfg = PipelineConfig(
            host=host,
            port=port,
            state_dir=state_dir,
            config_path=str(cfg_path),
        )
        seed_cfg.comfy.comfy_root = comfy_root
        seed_cfg.comfy.extra_model_paths_file = str(Path(state_dir) / "extra_model_paths.yaml")
        seed_cfg.berth.config_file = str(Path(state_dir) / "berth.toml")
        save_pipeline_config(seed_cfg, cfg_path)

        fresh_cfg = load_pipeline_config(cfg_path)
        self.config = fresh_cfg
        self.berth.pipeline_config = fresh_cfg
        self.berth.config = fresh_cfg.berth
        self.berth.llm_config = fresh_cfg.llm
        self.berth.comfy_direct_url = fresh_cfg.comfy.direct_url.rstrip("/")
        self.llm.config = fresh_cfg.llm
        self.comfy.config = fresh_cfg.comfy
        self.stacks = load_stacks(fresh_cfg, fresh_cfg.discovered_models)
        try:
            self.sync_extra_model_paths()
        except OSError:
            pass
        try:
            write_berth_toml(fresh_cfg)
        except Exception:
            pass
        return fresh_cfg

    async def bootstrap(self) -> dict[str, Any]:
        berth_status = await self.berth.get_status()
        comfy_caps = await self.comfy.probe_capabilities()
        return {
            "config": self.config.to_dict(),
            "berth": berth_status,
            "comfy": comfy_caps,
            "stacks": self.get_stacks_with_readiness(),
            "active_modality": self.config.active_modality,
            "active_video_stack_id": self.config.active_video_stack_id,
            "active_image_stack_id": self.config.active_image_stack_id,
            "krea2_edit_profiles": {
                k: {
                    "label": v["label"],
                    "description": v["description"],
                    "recipe": v["recipe"],
                    "slots": v["slots"],
                    "default_boost": v["default_boost"],
                    "composite_default_boost": v.get("composite_default_boost", v["default_boost"]),
                    "default_boost_first": v.get("default_boost_first", 1.0),
                    "recommended_range": v.get("recommended_range", [1.0, 5.0]),
                    "default_ref_position": v.get("default_ref_position", "auto (recipe)"),
                    "forced_ref_position": v.get("forced_ref_position"),
                }
                for k, v in KREA2_EDIT_PROFILES.items()
            },
            "attention_presets": ATTENTION_PRESETS,
            "cache_presets": CACHE_PRESETS,
            "prompt_presets": {
                k: {"label": v["label"], "system_prompt": v["system_prompt"]}
                for k, v in PROMPT_PRESETS.items()
            },
            "image_prompt_presets": {
                k: {"label": v["label"], "system_prompt": v["system_prompt"]}
                for k, v in KREA2_PROMPT_PRESETS.items()
            },
            "h3_image_prompt_presets": {
                k: {"label": v["label"], "system_prompt": v["system_prompt"]}
                for k, v in H3_IMAGE_PROMPT_PRESETS.items()
            },
            "moss_image_prompt_presets": {
                k: {"label": v["label"], "system_prompt": v["system_prompt"]}
                for k, v in MOSS_IMAGE_PROMPT_PRESETS.items()
            },
        }

    def build_workflow(
        self,
        req: H3GenerationRequest,
        *,
        stage_paths: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if stage_paths:
            staged_videos = {p: self.comfy.stage_media(Path(p)) for p in req.ref_videos}
            req = H3GenerationRequest(
                **{
                    **req.__dict__,
                    "ref_images": [self.comfy.stage_media(Path(p)) for p in req.ref_images],
                    "ref_videos": [staged_videos[p] for p in req.ref_videos],
                    "ref_audios": [self.comfy.stage_media(Path(p)) for p in req.ref_audios],
                    # Trims are keyed by source path; the graph sees the staged name.
                    "video_trims": {staged_videos.get(k, k): v for k, v in (req.video_trims or {}).items()},
                }
            )
        return build_h3_workflow(req, self.config)

    def build_krea2_workflow(
        self,
        req: Krea2GenerationRequest,
        *,
        stack_id: str | None = None,
        stage_paths: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if stage_paths:
            req = Krea2GenerationRequest(
                **{
                    **req.__dict__,
                    "ref_images": [self.comfy.stage_media(Path(p)) for p in req.ref_images[:2]],
                }
            )
        stack = get_stack(self.stacks, stack_id) or get_active_stack(self.config, self.stacks, modality="image")
        return build_krea2_workflow(req, self.config, stack=stack)

    async def create_image(
        self,
        req: Krea2GenerationRequest,
        *,
        stack_id: str | None = None,
        stage_paths: bool = True,
    ) -> dict[str, Any]:
        """Acquire Berth ComfyUI turn, build Krea 2 Turbo graph, and submit."""
        turn = await self.berth.acquire_comfy_turn()
        if not self.comfy._ws_connected:
            await self.comfy.ensure_ws_connected(timeout_s=3.0)
        graph, meta = self.build_krea2_workflow(req, stack_id=stack_id, stage_paths=stage_paths)
        submit_url = turn.get("comfy_url") if self.config.comfy.use_berth_proxy else self.config.comfy.direct_url
        prompt_id = await self.comfy.submit_workflow(graph, submit_url=submit_url)
        return {
            "prompt_id": prompt_id,
            "client_id": self.comfy.client_id,
            "turn": turn,
            "meta": meta,
            "workflow": graph,
        }

    def build_h3_image_workflow(
        self,
        req: H3ImageGenerationRequest,
        *,
        stack_id: str | None = None,
        stage_paths: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if stage_paths:
            req = H3ImageGenerationRequest(
                **{
                    **req.__dict__,
                    "ref_images": [self.comfy.stage_media(Path(p)) for p in req.ref_images[:16]],
                }
            )
        stack = get_stack(self.stacks, stack_id) or get_active_stack(self.config, self.stacks, modality="image")
        return build_h3_image_workflow(req, self.config, stack=stack)

    def build_moss_workflow(
        self,
        req: MossImageGenerationRequest,
        *,
        stack_id: str | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        stack = get_stack(self.stacks, stack_id)
        if stack is None or stack.get("adapter") != "moss_image":
            stack = next((s for s in self.stacks if s.get("adapter") == "moss_image"), None) or get_active_stack(self.config, self.stacks, modality="image")
        return _build_moss_workflow_graph(req, self.config, stack=stack)

    async def create_moss_image(
        self,
        req: MossImageGenerationRequest,
        *,
        stack_id: str | None = None,
    ) -> dict[str, Any]:
        """Acquire Berth ComfyUI turn, build MOSS Image graph, and submit."""
        turn = await self.berth.acquire_comfy_turn()
        if not self.comfy._ws_connected:
            await self.comfy.ensure_ws_connected(timeout_s=3.0)
        graph, meta = self.build_moss_workflow(req, stack_id=stack_id)
        submit_url = turn.get("comfy_url") if self.config.comfy.use_berth_proxy else self.config.comfy.direct_url
        prompt_id = await self.comfy.submit_workflow(graph, submit_url=submit_url)
        return {
            "prompt_id": prompt_id,
            "client_id": self.comfy.client_id,
            "turn": turn,
            "meta": meta,
            "workflow": graph,
        }

    async def requeue_workflow(self, graph: dict[str, dict[str, Any]], *, prompt_id: str) -> str:
        """Queue an already-built graph again under its prompt id (after a GPU out-of-memory
        error). ComfyUI reuses the cached outputs of the nodes that had finished."""
        turn = await self.berth.acquire_comfy_turn()
        if not self.comfy._ws_connected:
            await self.comfy.ensure_ws_connected(timeout_s=3.0)
        submit_url = turn.get("comfy_url") if self.config.comfy.use_berth_proxy else self.config.comfy.direct_url
        return await self.comfy.submit_workflow(graph, submit_url=submit_url, prompt_id=prompt_id)

    def build_refmod_workflow(
        self,
        subject: dict[str, Any],
        *,
        video_vae: str,
        audio_vae: str,
        settings: dict[str, Any] | None = None,
        stage_paths: bool = True,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        """Compile graph for a Reference Cluster subject (stages its enabled media)."""
        staged = {
            str(m["id"]): (self.comfy.stage_media(Path(m["path"])) if stage_paths else Path(m["path"]).name)
            for m in enabled_members(subject)
        }
        return build_refmod_workflow(subject, staged, video_vae=video_vae, audio_vae=audio_vae, settings=settings)

    async def create_refmod(
        self,
        subject: dict[str, Any],
        *,
        video_vae: str,
        audio_vae: str,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Acquire a Berth ComfyUI turn and queue a RefMod compile for ``subject``."""
        turn = await self.berth.acquire_comfy_turn()
        if not self.comfy._ws_connected:
            await self.comfy.ensure_ws_connected(timeout_s=3.0)
        graph, meta = self.build_refmod_workflow(subject, video_vae=video_vae, audio_vae=audio_vae, settings=settings)
        submit_url = turn.get("comfy_url") if self.config.comfy.use_berth_proxy else self.config.comfy.direct_url
        prompt_id = await self.comfy.submit_workflow(graph, submit_url=submit_url)
        return {"prompt_id": prompt_id, "meta": meta, "workflow": graph}

    async def create_h3_image(
        self,
        req: H3ImageGenerationRequest,
        *,
        stack_id: str | None = None,
        stage_paths: bool = True,
    ) -> dict[str, Any]:
        """Acquire Berth ComfyUI turn, build MiniMax H3 Image graph, and submit."""
        turn = await self.berth.acquire_comfy_turn()
        if not self.comfy._ws_connected:
            await self.comfy.ensure_ws_connected(timeout_s=3.0)
        graph, meta = self.build_h3_image_workflow(req, stack_id=stack_id, stage_paths=stage_paths)
        submit_url = turn.get("comfy_url") if self.config.comfy.use_berth_proxy else self.config.comfy.direct_url
        prompt_id = await self.comfy.submit_workflow(graph, submit_url=submit_url)
        return {
            "prompt_id": prompt_id,
            "client_id": self.comfy.client_id,
            "turn": turn,
            "meta": meta,
            "workflow": graph,
        }

    async def validate_workflow(self, graph: dict[str, dict[str, Any]]) -> list[str]:
        node_types = sorted({n["class_type"] for n in graph.values()})
        obj_info = await self.comfy.get_object_info(node_types)
        return validate_workflow_against_object_info(graph, obj_info)

    async def enhance_prompt(
        self,
        history: list[dict[str, Any]],
        user_text: str,
        attachments: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        async for ev in self.llm.stream_chat(history, user_text, attachments, **kwargs):
            yield ev

    async def create_video(
        self,
        req: H3GenerationRequest,
        *,
        stage_paths: bool = True,
    ) -> dict[str, Any]:
        """Acquire Berth ComfyUI turn, build Keystone+Core MiniMax H3 graph, and submit."""
        turn = await self.berth.acquire_comfy_turn()
        if not self.comfy._ws_connected:
            await self.comfy.ensure_ws_connected(timeout_s=3.0)
        graph, meta = self.build_workflow(req, stage_paths=stage_paths)
        submit_url = turn.get("comfy_url") if self.config.comfy.use_berth_proxy else self.config.comfy.direct_url
        prompt_id = await self.comfy.submit_workflow(graph, submit_url=submit_url)
        return {
            "prompt_id": prompt_id,
            "client_id": self.comfy.client_id,
            "turn": turn,
            "meta": meta,
            "workflow": graph,
        }

    async def cancel_comfy(self) -> bool:
        cleared = await self.comfy.clear_queue()
        interrupted = await self.comfy.interrupt()
        return bool(interrupted or cleared)

    async def telemetry(self) -> dict[str, Any]:
        berth_status = await self.berth.get_status()
        queue = await self.comfy.get_queue()
        q_running = len(queue.get("queue_running") or [])
        q_pending = len(queue.get("queue_pending") or [])
        return {
            "vram": berth_status["gpu"],
            "ram": berth_status["ram"],
            "berth": {
                "daemon_up": berth_status["berth_daemon_up"],
                "gateway_up": berth_status["gateway_up"],
                "mode": berth_status["mode"],
                "active_backend": berth_status["active_backend"],
                "active_model": berth_status["active_model"],
                "holder": berth_status["holder"],
                "leases": berth_status["leases"],
                "waiters": berth_status["waiters"],
                "squatters": berth_status["squatters"],
                "other_apps_mib": berth_status.get("other_apps_mib", 0),
                "other_apps": berth_status.get("other_apps", []),
                "usable_lease_mib": berth_status.get("usable_lease_mib", 0),
                "glimmer_budget": berth_status["glimmer_budget"],
                # The Berth tab shows the active speculation type; send the summary, not the
                # per-mode table (this payload is broadcast every 1.5 s).
                "speculation": {
                    k: (berth_status.get("speculation") or {}).get(k)
                    for k in ("mode", "type", "detail", "draft_model", "draft_n_max", "fit_level", "fit_fallback")
                    if (berth_status.get("speculation") or {}).get(k) is not None
                },
            },
            "comfy": {
                "ws_connected": self.comfy._ws_connected,
                "queue_running": q_running,
                "queue_pending": q_pending,
                "queue_total": q_running + q_pending,
            },
        }


def load_pipeline(config_path: str | Path | None = None) -> KeystonePipeline:
    cfg = load_pipeline_config(config_path)
    berth = ensure_berth_stack(cfg)
    llm = load_vision_llm(cfg.llm, berth)
    comfy = ComfyAPIClient(cfg.comfy, base_url=cfg.comfy.direct_url)
    return KeystonePipeline(config=cfg, berth=berth, llm=llm, comfy=comfy)
