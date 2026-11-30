"""Live ComfyUI model-store hot-reload route for keystone."""
from __future__ import annotations

import logging
from pathlib import Path

import folder_paths
from aiohttp import web

LOG = logging.getLogger("Keystone.model_paths")
DEFAULT_EXTRA_YAML = Path.home() / ".local" / "share" / "keystone" / "extra_model_paths.yaml"
_REGISTERED = False


def reload_extra_model_paths(yaml_path: str | Path | None = None) -> dict:
    """Load/merge extra_model_paths.yaml into ComfyUI folder_paths and clear filename caches."""
    target = Path(yaml_path) if yaml_path else DEFAULT_EXTRA_YAML
    if not target.is_file():
        return {"ok": False, "error": f"extra_model_paths.yaml not found: {target}"}

    from utils.extra_config import load_extra_path_config

    load_extra_path_config(str(target))
    if hasattr(folder_paths, "filename_list_cache") and isinstance(folder_paths.filename_list_cache, dict):
        folder_paths.filename_list_cache.clear()
    LOG.info("Keystone: reloaded ComfyUI model paths from %s", target)
    return {
        "ok": True,
        "yaml_path": str(target),
        "counts": {
            "diffusion_models": len(folder_paths.get_filename_list("diffusion_models")),
            "text_encoders": len(folder_paths.get_filename_list("text_encoders")),
            "vae": len(folder_paths.get_filename_list("vae")),
            "vae_approx": len(folder_paths.get_filename_list("vae_approx")),
            "loras": len(folder_paths.get_filename_list("loras")),
        },
    }


def register_model_paths_route() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        from server import PromptServer
    except Exception:
        return
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        return

    @inst.routes.post("/keystone/reload_model_paths")
    async def _handle_reload_model_paths(request: web.Request) -> web.Response:
        yaml_path: str | None = None
        try:
            if request.can_read_body:
                body = await request.json()
                if isinstance(body, dict) and body.get("yaml_path"):
                    yaml_path = str(body["yaml_path"])
        except Exception:
            pass
        result = reload_extra_model_paths(yaml_path)
        return web.json_response(result, status=200 if result.get("ok") else 400)

    _REGISTERED = True
    LOG.info("Keystone: registered POST /keystone/reload_model_paths")
