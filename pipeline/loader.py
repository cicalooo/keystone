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
    PipelineConfig,
    discover_local_models,
    load_pipeline_config,
    save_pipeline_config,
    write_comfy_extra_model_paths,
)
from .h3_image_workflow import build_h3_image_workflow
from .h3_workflow import build_h3_workflow, validate_workflow_against_object_info
from .krea2_workflow import KREA2_EDIT_PROFILES, build_krea2_workflow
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

    async def start(self) -> None:
        await self.comfy.start_ws_listener()

    async def close(self) -> None:
        await self.comfy.close()
        await self.berth.close()

    def subscribe_events(self, handler: EventHandler) -> None:
        self.comfy.add_event_handler(handler)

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
        }

    def build_workflow(
        self,
        req: H3GenerationRequest,
        *,
        stage_paths: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if stage_paths:
            req = H3GenerationRequest(
                **{
                    **req.__dict__,
                    "ref_images": [self.comfy.stage_media(Path(p)) for p in req.ref_images],
                    "ref_videos": [self.comfy.stage_media(Path(p)) for p in req.ref_videos],
                    "ref_audios": [self.comfy.stage_media(Path(p)) for p in req.ref_audios],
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

    async def create_h3_image(
        self,
        req: H3ImageGenerationRequest,
        *,
        stack_id: str | None = None,
        stage_paths: bool = True,
    ) -> dict[str, Any]:
        """Acquire Berth ComfyUI turn, build MiniMax H3 Image graph, and submit."""
        turn = await self.berth.acquire_comfy_turn()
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
                "glimmer_budget": berth_status["glimmer_budget"],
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
