"""Configuration management for Cascade."""

import os
from pathlib import Path
from typing import Optional, Dict, Any, Collection
import yaml

from .models import (
    DEFAULT_MODELS,
    ESCALATION_TARGETS,
    FALLBACK_MODELS,
    FAST_MODELS,
    LATENCY_FALLBACKS,
    RECON_MODEL,
    ROUTER_MODEL,
)
from .dotenv import load_dotenv
from .providers.base import ProviderConfig
from .theme import MODE_CYCLE, MODES, normalize_work_mode


def _open_owner_only(path: Path):
    """Open *path* for writing as a file only its owner can read (0600).

    The config holds API keys. A file that already exists looser (a copy, an
    older install) is tightened as well, so no save leaves keys readable.
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "w")


_DEFAULT_MODE_CONFIG = {
    mode_name: {
        "provider": mode_cfg["provider"],
        "model": mode_cfg["model"],
    }
    for mode_name, mode_cfg in MODES.items()
}

# OAuth-backed providers store a read-through reference, never the live token:
# apply_credential writes the sentinel and the key resolver dereferences it via
# the source CLI's auth file at read time. This keeps the secret off disk and
# always current (OAuth tokens refresh; a persisted copy would go stale).
_CLI_CREDENTIAL_SENTINELS = {
    "claude": "@claude-cli",
    "openai": "@codex-cli",
    "gemini": "@gemini-cli",
}

# Lanes that can carry their own upstream-routing block, as
# ``<lane>_provider_preferences`` in the orchestration config. They want
# genuinely different things: a router or verifier round emits a few dozen
# tokens, so time-to-first-token dominates and a latency sort wins; a recon or
# worker round emits hundreds, so throughput does. Round latency is
# ``ttft + tokens / tps``, which puts the crossover near 60 output tokens per
# round on typical hosts -- and because a tool loop pays ttft EVERY round, a
# slow-to-start host taxes the whole turn.
#
# The exception is cache stickiness: prompt caches are per-host, so a lane whose
# prompt grows across rounds (worker, orchestrator) is usually better pinned to
# one host -- via ``order``/``only`` -- than re-sorted per request, since a host
# change re-pays full input price on a mostly-cached prompt.
ROUTING_LANES = ("router", "recon", "escalation", "orchestrator", "worker", "verifier")


class ConfigManager:
    """Manage Cascade configuration from YAML."""

    def __init__(self, config_path: Optional[str] = None):
        # Before anything resolves a ${VAR}: a .env lets the config hold only the
        # reference while the secret stays in one gitignored file. A real export
        # still wins, so this can never override a shell or CI credential.
        load_dotenv()
        self.config_path = Path(config_path or "~/.config/cascade/config.yaml").expanduser()
        self.data = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            self._create_default_config()
            return self._read_yaml()
        
        return self._read_yaml()

    def _read_yaml(self) -> Dict[str, Any]:
        """Read and parse YAML file."""
        try:
            with open(self.config_path, "r") as f:
                content = yaml.safe_load(f)
                return content or {}
        except Exception as e:
            print(f"Error reading config: {e}")
            return {}

    def _create_default_config(self) -> None:
        """Create default configuration file."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        default_config = {
            "providers": {
                "gemini": {
                    "enabled": False,
                    "api_key": "${GEMINI_API_KEY}",
                    "model": DEFAULT_MODELS["gemini"],
                    "fast_model": FAST_MODELS["gemini"],
                    "temperature": 0.7,
                },
                "claude": {
                    "enabled": False,
                    "api_key": "${CLAUDE_API_KEY}",
                    "model": DEFAULT_MODELS["claude"],
                    "fast_model": FAST_MODELS["claude"],
                    "temperature": 0.7,
                },
                "openrouter": {
                    "enabled": False,
                    "api_key": "${OPENROUTER_API_KEY}",
                    "model": DEFAULT_MODELS["openrouter"],
                    # A failed run hands off to the stronger glm provider
                    # rather than staying on the bulk model.
                    "escalate_to": ESCALATION_TARGETS["openrouter"],
                    "fallback_model": FALLBACK_MODELS["openrouter"],
                    # Speed-over-quality one-shot tier (/ultrafast, /fast): fast,
                    # cheap, and -- unlike the old mercury-2 default (9% cache-hit)
                    # -- it caches well (~93%), so it stays cheap under Cascade's
                    # cache-heavy traffic instead of cold-prefilling every turn.
                    "fast_model": FAST_MODELS["openrouter"],
                    "temperature": 0.7,
                    # No static host order: it is computed per request from
                    # OpenRouter's endpoint metadata (cache-read price
                    # dominant, then quantization and throughput), because one
                    # order is only ever right for one model and this lane runs
                    # several. require_parameters keeps OpenRouter off hosts
                    # that don't honor tool_choice/tools -- a common silent
                    # cause of a model that "can't" tool-call on some endpoints
                    # but works on others.
                    "provider_preferences": {
                        "allow_fallbacks": True,
                        "require_parameters": True,
                    },
                    # Some models price in TIERS: gpt-5.6-luna charges double
                    # for prompt tokens, cache reads and cache writes once the
                    # prompt passes 272,000 tokens. Cache reads are the bulk of
                    # agent traffic, so drifting past that step doubles the
                    # dominant cost term for no capacity reason. On (default),
                    # compaction prefers to fire just below the cliff --
                    # crossing it is still allowed, it just costs more. The
                    # cliff itself is read from OpenRouter's endpoint metadata,
                    # never hardcoded; set price_cliff_tokens to pin one.
                    # Turn this off to trade money for context that is only
                    # ever compacted when the window itself demands it.
                    "respect_price_cliff": True,
                },
                "openai": {
                    "enabled": False,
                    "api_key": "${OPENAI_API_KEY}",
                    "model": DEFAULT_MODELS["openai"],
                    "temperature": 0.7,
                },
                "kimi": {
                    "enabled": False,
                    "api_key": "${KIMI_API_KEY}",
                    "base_url": "https://api.moonshot.ai/v1",
                    "model": DEFAULT_MODELS["kimi"],
                    "temperature": 0.7,
                },
                "vercel": {
                    # Vercel AI Gateway: one key fronting Anthropic, OpenAI,
                    # Google, Bedrock and Vertex at list rate with no markup --
                    # including Bedrock without an AWS account of your own.
                    # Model ids are the gateway's OWN creator/model slugs, which
                    # differ from OpenRouter's (anthropic/claude-opus-5 here vs
                    # z-ai/glm-5.2 there), so set one explicitly; there is no
                    # default, and a wrong-catalogue guess fails at request time.
                    "enabled": False,
                    "api_key": "${AI_GATEWAY_API_KEY}",
                    "base_url": "https://ai-gateway.vercel.sh/v1",
                    "model": "anthropic/claude-opus-5",
                    "temperature": 0.7,
                    # The gateway ranks live providers itself. "cost" takes the
                    # cheapest; "ttft" the lowest latency; "tps" the highest
                    # throughput. `only`/`order` accept provider slugs
                    # (e.g. ["bedrock", "anthropic"]) to pin or prioritize.
                    "provider_preferences": {"sort": "cost"},
                },
                "local": {
                    # Keyless OpenAI-compatible model on THIS machine (fast tier).
                    # Flip enabled to true to use it -- no API key required.
                    "enabled": False,
                    "requires_key": False,
                    "base_url": "http://127.0.0.1:8080/v1",
                    "model": DEFAULT_MODELS["local"],
                    "temperature": 0.7,
                    # Self-hosted small window -- keeps the agentic loop from
                    # overflowing a 32K-context local model.
                    "context_window": 32768,
                },
                "glm": {
                    # Keyless OpenAI-compatible model on a remote box (strong tier).
                    # local -> glm escalation is handled by routing (see roadmap).
                    "enabled": False,
                    "requires_key": False,
                    "base_url": "http://512s2.netbird.cloud:52415/v1",
                    "model": DEFAULT_MODELS["glm"],
                    "temperature": 0.7,
                    "context_window": 32768,
                },
                "deepseek": {
                    # Self-hosted DeepSeek on a mesh endpoint. When it has
                    # produced nothing within the deadline (offline, cold model
                    # swap, unroutable address), the request reruns on
                    # openrouter's hosted twin.
                    "enabled": False,
                    "requires_key": False,
                    "base_url": "http://127.0.0.1:8210/v1",
                    "model": DEFAULT_MODELS["deepseek"],
                    "temperature": 0.7,
                    "context_window": 1048576,
                    "first_token_deadline": 20,
                    "fallback_provider": LATENCY_FALLBACKS["deepseek"],
                    "escalate_to": ESCALATION_TARGETS["deepseek"],
                },
            },
            "defaults": {
                "provider": "kimi",
                "theme": "deep-stream",
            },
            "modes": _DEFAULT_MODE_CONFIG,
            "prompts": {
                "use_default_system_prompt": True,
            },
            "memory": {
                # How much cross-provider context to carry between model switches.
                # off     -> no prior context
                # summary -> carry compact handoff summary + provider-local turns
                # full    -> carry recent full transcript across providers
                "cross_model_memory": "summary",
                # Tier-2 structured summary at compaction (fast-tier model call).
                "compaction_summary": True,
                # One-shot CLI: refresh the heuristic handoff every N turns.
                "summary_turn_interval": 6,
                # Hard cap for compact summary text included in prompts.
                "summary_max_chars": 1800,
            },
            "hooks": [],
            "permissions": {
                # Popup-free by design: routine work runs immediately and
                # ambiguous actions are classified by a fresh tool-less model.
                "posture": "auto",
                "allow": [],
                "deny": [],
                # Compatibility name: entries here force background review.
                "ask": [],
                "reviewer": {
                    "enabled": True,
                    # Pin the reviewer to a fast, always-reachable model.
                    # Leaving this empty resolved through the default provider,
                    # and when THAT was unreachable the reviewer silently went
                    # with it -- collapsing the auto posture's middle tier into
                    # "deny everything ambiguous". The safety tier must not
                    # depend on whichever model the user happens to be running.
                    "provider": "openrouter",
                    "model": ROUTER_MODEL,
                    # A full LLM round-trip; 6s was too tight and, since a
                    # reviewer timeout fails closed, transient slowness silently
                    # denied safe actions (a plain `git log` was blocked live).
                    "timeout": 25.0,
                },
            },
            "tools": {
                "reflection": True,
                "file_ops": True,
                # Surgical edit + code-search/glob for direct-API chat models, so a
                # one-line change is a str_replace, not a whole-file rewrite.
                "file_edit": True,
                # Shell + web for direct-API chat models. On by default now
                # that the permission engine gates every call (auto posture:
                # transparent commands auto-approve, the rest are reviewed;
                # web_search auto-approves, web_fetch is reviewed per host).
                # Set to false to disable a lane entirely regardless of posture.
                "exec": True,
                "web": True,
            },
            "workflows": {
                "verify": {
                    "lint": "ruff check .",
                    "test": "python -m pytest -x -q",
                    "build": "",
                    "audit": "",
                },
            },
            "orchestration": {
                # Normal prompts in these modes are classified into chat,
                # read-only reconnaissance, focused solve, sequential pipeline,
                # or safe fanout. Slash commands remain useful as debug controls.
                "enabled": True,
                "modes": ["plan", "build", "test"],
                "router_provider": "openrouter",
                "router_model": ROUTER_MODEL,
                # Per-lane upstream routing. Unset lanes inherit
                # provider_preferences below, so name a lane only to differ.
                # A router round emits a few dozen tokens: time-to-first-token
                # IS its latency, and a tool loop pays that again every round --
                # so sort for latency here, and for throughput on lanes that
                # emit hundreds of tokens per round (recon, worker).
                #
                # The sort vocabulary belongs to the gateway, not to Cascade:
                # OpenRouter takes price/throughput/latency, the Vercel gateway
                # takes cost/tps/ttft. Set the one your lane's provider speaks;
                # the Vercel lane drops a value it does not recognise rather
                # than failing the request.
                "router_provider_preferences": {
                    "sort": "latency",
                    "allow_fallbacks": True,
                    "require_parameters": True,
                },
                "recon_provider": "openrouter",
                "recon_model": RECON_MODEL,
                "recon_provider_preferences": {
                    "sort": "throughput",
                    "allow_fallbacks": True,
                    "require_parameters": True,
                },
                # Empty = fall back to the test mode binding. Set it to
                # decouple "what takes over when the worker fails" from
                # "what model do I want in test mode".
                "escalation_provider": "",
                "escalation_model": "",
                "fast_provider": "openrouter",
                "fast_model": FAST_MODELS["openrouter"],
                "fast_provider_preferences": {
                    "allow_fallbacks": True,
                    "require_parameters": True,
                },
                "provider_preferences": {
                    # No `order` here on purpose: it would be dead config.
                    # _prefs_for resolves the host order per request from live
                    # endpoint metadata, ranked on cache-read price, quantization
                    # and throughput, so anything pinned here is overwritten.
                    "allow_fallbacks": True,
                    "require_parameters": True,
                },
                "recon_max_rounds": 16,
            },
            "integrations": {
                "shannon": {
                    "path": "",
                },
            },
            # User-supplied MCP servers, plugged in as tools. Empty by default:
            # inert until the user adds one. Each entry is
            # name -> {command, args, env, enabled, timeout}; every tool the
            # server advertises becomes an mcp__<name>__<tool> tool.
            "mcp_servers": {},
        }
        
        with _open_owner_only(self.config_path) as f:
            yaml.dump(default_config, f, default_flow_style=False)

    def apply_credential(self, provider_name: str, token: str, overwrite: bool = False) -> None:
        """Auto-enable a provider using a detected CLI credential.

        Only applies if the provider isn't already enabled with a resolved key,
        unless overwrite=True.
        """
        providers = self.data.setdefault("providers", {})
        entry = providers.setdefault(provider_name, {})

        # Don't overwrite if already enabled with a real key
        existing_key = self._resolve_env_var(entry.get("api_key", ""))
        if entry.get("enabled") and existing_key:
            if not overwrite:
                return

        entry["enabled"] = True
        # Never persist the OAuth secret: store a sentinel that get_provider_config
        # resolves read-through. Providers without a source CLI (e.g. openrouter's
        # pasted API key) keep storing their value.
        entry["api_key"] = _CLI_CREDENTIAL_SENTINELS.get(provider_name, token)
        entry.setdefault("model", DEFAULT_MODELS.get(provider_name, ""))
        if provider_name == "openrouter":
            entry.setdefault("fallback_model", FALLBACK_MODELS["openrouter"])
            entry.setdefault("fast_model", FAST_MODELS["openrouter"])
        if provider_name == "kimi":
            entry.setdefault("base_url", "https://api.moonshot.ai/v1")
        entry.setdefault("temperature", 0.7)

    def get_provider_config(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get configuration for a specific provider."""
        provider_data = self.data.get("providers", {}).get(provider_name, {})

        if not provider_data.get("enabled", False):
            return None

        api_key = self._resolve_api_key(provider_data.get("api_key", ""))
        # Self-hosted / local endpoints can opt out of the key requirement.
        if not api_key and provider_data.get("requires_key", True):
            return None

        return ProviderConfig(
            api_key=api_key,
            model=provider_data.get("model", ""),
            base_url=provider_data.get("base_url"),
            temperature=provider_data.get("temperature", 0.7),
            max_tokens=provider_data.get("max_tokens"),
            reasoning=provider_data.get("reasoning"),
            fallback_model=provider_data.get("fallback_model"),
            context_window=provider_data.get("context_window"),
            price_cliff_tokens=provider_data.get("price_cliff_tokens"),
            respect_price_cliff=provider_data.get("respect_price_cliff", True),
            provider_preferences=provider_data.get("provider_preferences"),
            fallback_provider=provider_data.get("fallback_provider"),
            first_token_deadline=provider_data.get("first_token_deadline"),
            stream_tool_loop=provider_data.get("stream_tool_loop", True),
            auth_mode=provider_data.get("auth_mode", "auto"),
            auth_file=provider_data.get("auth_file"),
            reasoning_effort=provider_data.get("reasoning_effort", "low"),
            acp_command=provider_data.get("acp_command"),
            acp_home=provider_data.get("acp_home"),
            acp_timeout=provider_data.get("acp_timeout", 300.0),
            acp_models=provider_data.get("acp_models"),
            models=provider_data.get("models"),
            discover_models=provider_data.get("discover_models", True),
        )

    def _resolve_api_key(self, value: str) -> str:
        """Resolve a stored api_key reference to a live secret, in memory only.

        Two indirections, neither of which persists the resolved secret:
          - a ``@<cli>-cli`` sentinel -> the current OAuth token from the source
            CLI's auth file (read-through, so a refreshed token is always current)
          - ``${VAR}`` -> environment variable
        Any other value (including a legacy inlined token) passes through
        unchanged, so existing configs keep working.
        """
        detector = self._cli_sentinel_detector(value)
        if detector is not None:
            cred = detector()
            return cred.token if cred is not None else ""
        return self._resolve_env_var(value)

    @staticmethod
    def _cli_sentinel_detector(value: str):
        """Return the detect_* function a CLI sentinel resolves through, or None.

        Imported at call time so tests (and refreshed tokens) see the current
        detectors rather than a reference captured at module load.
        """
        from . import auth
        return {
            "@claude-cli": auth.detect_claude,
            "@codex-cli": auth.detect_codex,
            "@gemini-cli": auth.detect_gemini,
        }.get(value)

    def _resolve_env_var(self, value: str) -> str:
        """Resolve environment variable references like ${VAR_NAME}."""
        if not value.startswith("${") or not value.endswith("}"):
            return value

        var_name = value[2:-1]
        return os.getenv(var_name, "")

    def get_default_provider(self) -> str:
        """Get the default provider name."""
        return self.data.get("defaults", {}).get("provider", "kimi")

    def get_mode_config(self, mode_name: str) -> Dict[str, str]:
        """Return provider/model config for a mode with builtin bindings applied.

        The builtin binding is a provider/model PAIR. A user override of the
        provider alone invalidates the builtin model with it -- otherwise the
        old provider's model id would be sent to the new provider (e.g.
        openrouter's "deepseek/..." id to a self-hosted endpoint). With no
        explicit mode model, the new provider's own configured model applies.
        """
        mode_name = normalize_work_mode(mode_name)
        modes = self.data.get("modes", {})
        # Cascade mode is DEFINED as "the plan binding" -- the orchestrator is
        # the participant the user addresses in a run. Deriving it live (unless
        # the user writes an explicit `cascade:` block) keeps it in lockstep
        # with plan; the static MODES copy is frozen at import from repo
        # defaults, and reading it stamped the default plan model onto the
        # active provider whenever /cascade was toggled on.
        if mode_name == "cascade" and not isinstance(modes.get("cascade"), dict):
            return self.get_mode_config("plan")
        base = dict(_DEFAULT_MODE_CONFIG.get(mode_name, {}))
        raw = modes.get(mode_name, {})
        if mode_name == "general" and mode_name not in modes:
            raw = modes.get("regular", {})
        if isinstance(raw, dict):
            provider = raw.get("provider")
            model = raw.get("model")
            if isinstance(provider, str) and provider.strip():
                overridden = provider.strip().lower()
                if overridden != base.get("provider"):
                    base["model"] = ""
                base["provider"] = overridden
            if isinstance(model, str) and model.strip():
                base["model"] = model.strip()
        return base

    def get_mode_provider(self, mode_name: str) -> str:
        """Return the configured provider for a mode."""
        return self.get_mode_config(mode_name).get(
            "provider",
            MODES.get(mode_name, {}).get("provider", "kimi"),
        )

    def get_mode_model_override(self, mode_name: str) -> str:
        """Return the configured model override for a mode, if any."""
        return self.get_mode_config(mode_name).get("model", "")

    def get_model_for(self, provider_name: str, mode_name: Optional[str] = None, fast: bool = False) -> str:
        """Resolve the model to use for a provider in the given mode."""
        provider_data = self.data.get("providers", {}).get(provider_name, {})
        if fast:
            fast_model = str(provider_data.get("fast_model", "") or "").strip()
            if fast_model:
                return fast_model

        if mode_name:
            mode_cfg = self.get_mode_config(mode_name)
            mode_provider = mode_cfg.get("provider", "")
            mode_model = mode_cfg.get("model", "")
            if mode_provider == provider_name and mode_model:
                return mode_model

        return str(provider_data.get("model", "") or "").strip()

    def get_bulk_model(self, provider_name: str, mode_name: Optional[str] = None) -> str:
        """Resolve the bulk (cheap-tier) model for /solve's early iterations.

        Prefers an explicit ``bulk_model``; otherwise uses the provider's frontier
        ``model``. It deliberately does NOT fall back to ``fast_model`` -- that slot
        is the /ultrafast speed lane (often a fast-but-flaky model), which must never
        become /solve's builder. Set ``bulk_model`` to run a cheaper model first and
        escalate to ``model`` on failure.
        """
        provider_data = self.data.get("providers", {}).get(provider_name, {})
        bulk_model = str(provider_data.get("bulk_model", "") or "").strip()
        if bulk_model:
            return bulk_model
        return self.get_model_for(provider_name, mode_name, fast=False)

    def get_escalation_lane(self, provider_name: str) -> Optional[tuple[str, str]]:
        """Return the ``(provider, model)`` lane that takes over when *provider_name* stalls.

        This is the single source of truth for escalation. ``orchestration.
        escalation_provider`` / ``escalation_model`` win over the per-provider
        ``providers.<name>.escalate_to`` because the orchestration block is a lane
        the user picked *for orchestration* -- an explicit choice about which model
        should finish hard work -- while ``escalate_to`` is only a per-provider
        default shipped with Cascade. Honouring the default over the choice is how
        a run ends up on a model the user never selected.

        An empty model means "use that provider's own frontier model". Returns None
        when nothing is configured, i.e. stay within the same provider (bulk model
        -> frontier model).
        """
        orchestration = self.get_orchestration_config()
        model = str(orchestration.get("escalation_model", "") or "").strip()
        provider = str(orchestration.get("escalation_provider", "") or "").strip()
        if model or provider:
            # A bare model is an OpenRouter slug by convention (see swarm.roles).
            return (provider or "openrouter", model)
        provider_data = self.data.get("providers", {}).get(provider_name, {})
        target = str(provider_data.get("escalate_to", "") or "").strip()
        return (target, "") if target else None

    def get_escalation_target(self, provider_name: str) -> Optional[tuple[str, str]]:
        """Alias kept for existing call sites; see :meth:`get_escalation_lane`."""
        return self.get_escalation_lane(provider_name)

    def get_default_mode_for_provider(self, provider_name: str) -> str:
        """Return the first configured mode that maps to the given provider."""
        for mode_name in MODE_CYCLE:
            if self.get_mode_provider(mode_name) == provider_name:
                return mode_name
        for mode_name, mode_cfg in MODES.items():
            if mode_cfg.get("provider") == provider_name:
                return mode_name
        return "build"

    def get_available_modes(self, configured_providers: Collection[str] | None = None) -> tuple[str, ...]:
        """Return modes whose configured provider exists in this session."""
        if not configured_providers:
            return MODE_CYCLE
        available = set(configured_providers)
        return tuple(
            mode_name
            for mode_name in MODE_CYCLE
            if self.get_mode_provider(mode_name) in available
        )

    def get_enabled_providers(self) -> list[str]:
        """Get list of enabled provider names."""
        providers = self.data.get("providers", {})
        return [name for name, config in providers.items() if config.get("enabled", False)]

    def get_prompt_config(self) -> Dict[str, Any]:
        """Get prompt system configuration.

        Unknown keys carried by an older user config are merged through
        untouched rather than rejected, so a stale file still loads.
        """
        defaults = {
            "use_default_system_prompt": True,
        }
        config = self.data.get("prompts", {})
        return {**defaults, **config} if config else defaults

    def get_memory_config(self) -> Dict[str, Any]:
        """Get memory behavior configuration."""
        defaults: Dict[str, Any] = {
            "cross_model_memory": "summary",
            "compaction_summary": True,
            "summary_turn_interval": 6,
            "summary_max_chars": 1800,
        }
        config = self.data.get("memory", {})
        merged = {**defaults, **(config or {})}

        policy = str(merged.get("cross_model_memory", "summary")).lower()
        if policy not in ("off", "summary", "full"):
            policy = "summary"
        merged["cross_model_memory"] = policy

        try:
            interval = int(merged.get("summary_turn_interval", 6))
        except Exception:
            interval = 6
        merged["summary_turn_interval"] = max(1, interval)

        try:
            max_chars = int(merged.get("summary_max_chars", 1800))
        except Exception:
            max_chars = 1800
        merged["summary_max_chars"] = max(400, max_chars)

        merged["compaction_summary"] = bool(merged.get("compaction_summary", True))


        return merged

    def get_hooks_config(self) -> list:
        """Get hooks configuration (list of hook definitions)."""
        return self.data.get("hooks", [])

    def get_permissions_config(self) -> Dict[str, Any]:
        """Popup-free permission broker configuration.

        Project-level policy is merged conservatively by CascadeCore: checked-in
        configuration may tighten policy but cannot enable yolo or add allows.
        """
        defaults: Dict[str, Any] = {
            "posture": "auto",
            "allow": [],
            "deny": [],
            "ask": [],
            "reviewer": {
                "enabled": True,
                "provider": "",
                "model": "",
                "timeout": 25.0,
            },
        }
        config = self.data.get("permissions", {})
        merged = {**defaults, **(config or {})}
        posture = str(merged.get("posture", "auto")).lower()
        if posture not in ("auto", "yolo", "safe", "readonly"):
            posture = "auto"
        merged["posture"] = posture
        for key in ("allow", "deny", "ask"):
            value = merged.get(key)
            merged[key] = [str(v) for v in value] if isinstance(value, list) else []
        raw_reviewer = merged.get("reviewer")
        reviewer = dict(defaults["reviewer"])
        if isinstance(raw_reviewer, dict):
            reviewer.update(raw_reviewer)
        reviewer["enabled"] = bool(reviewer.get("enabled", True))
        reviewer["provider"] = str(reviewer.get("provider") or "")
        reviewer["model"] = str(reviewer.get("model") or "")
        try:
            timeout = float(reviewer.get("timeout", 25.0))
        except (TypeError, ValueError):
            timeout = 10.0
        reviewer["timeout"] = min(max(timeout, 0.1), 60.0)
        merged["reviewer"] = reviewer
        return merged

    def get_tools_config(self) -> Dict[str, bool]:
        """Get tools enable/disable configuration."""
        defaults = {
            "reflection": True,
            "file_ops": True,
            "file_edit": True,
            # On by default; the permission engine gates every call. An
            # explicit tools.<name> in the user config still overrides.
            "exec": True,
            "web": True,
        }
        config = self.data.get("tools", {})
        return {**defaults, **config} if config else defaults

    def get_workflows_config(self) -> Dict[str, Any]:
        """Get workflows configuration (verify commands, etc.)."""
        defaults: Dict[str, Any] = {
            "verify": {
                "lint": "ruff check .",
                "test": "python -m pytest -x -q",
                "build": "",
                "audit": "",
            },
        }
        config = self.data.get("workflows", {})
        return {**defaults, **config} if config else defaults

    def goal_attempt_limit(self) -> int:
        """Maximum verified attempts per Goal prompt."""
        section = self.get_workflows_config().get("goal", {})
        value = section.get("max_attempts", 3) if isinstance(section, dict) else None
        if type(value) is not int or value < 1:
            raise ValueError("workflows.goal.max_attempts must be a positive integer")
        return value

    def get_orchestration_config(self) -> Dict[str, Any]:
        """Return sanitized automatic workflow-routing configuration."""
        defaults: Dict[str, Any] = {
            "enabled": True,
            "local_router": True,
            "modes": ["plan", "build", "test"],
            "router_provider": "openrouter",
            "router_model": ROUTER_MODEL,
            # See ROUTING_LANES: latency for the short lanes, throughput for the
            # long ones. Unset lanes inherit provider_preferences.
            "router_provider_preferences": {
                "sort": "latency",
                "allow_fallbacks": True,
                "require_parameters": True,
            },
            "recon_provider": "openrouter",
            "recon_model": RECON_MODEL,
            "recon_provider_preferences": {
                "sort": "throughput",
                "allow_fallbacks": True,
                "require_parameters": True,
            },
            "escalation_provider": "",
            "escalation_model": "",
            "fast_provider": "openrouter",
            "fast_model": FAST_MODELS["openrouter"],
            "fast_provider_preferences": {
                "allow_fallbacks": True,
                "require_parameters": True,
            },
            # No `order` here: this is the fallback for every lane without its
            # own preferences, so a host pin would follow models it was never
            # chosen for and defeat the per-model host ranking.
            "provider_preferences": {
                "allow_fallbacks": True,
                "require_parameters": True,
            },
            "recon_max_rounds": 16,
        }
        raw = self.data.get("orchestration", {})
        merged = {**defaults, **(raw if isinstance(raw, dict) else {})}
        merged["enabled"] = bool(merged.get("enabled", True))
        merged["local_router"] = bool(merged.get("local_router", True))

        raw_modes = merged.get("modes", defaults["modes"])
        if not isinstance(raw_modes, (list, tuple)):
            raw_modes = defaults["modes"]
        modes = [
            str(mode).strip().lower()
            for mode in raw_modes
            if str(mode).strip().lower() in MODE_CYCLE
        ]
        merged["modes"] = modes or list(defaults["modes"])

        for key in (
            "router_provider",
            "router_model",
            "recon_provider",
            "recon_model",
            "fast_provider",
            "fast_model",
        ):
            value = str(merged.get(key, defaults[key]) or "").strip()
            merged[key] = value or defaults[key]

        # Empty is meaningful here -- it selects the test-mode fallback -- so
        # these are normalised but never defaulted away.
        for key in ("escalation_provider", "escalation_model"):
            merged[key] = str(merged.get(key, "") or "").strip()

        preferences = merged.get("provider_preferences")
        if not isinstance(preferences, dict):
            preferences = defaults["provider_preferences"]
        merged["provider_preferences"] = dict(preferences)
        fast_preferences = merged.get("fast_provider_preferences")
        if not isinstance(fast_preferences, dict):
            fast_preferences = defaults["fast_provider_preferences"]
        merged["fast_provider_preferences"] = dict(fast_preferences)

        # Per-lane routing, resolved most-specific-first: this lane's own block,
        # else an explicit global one, else Cascade's built-in lane default.
        # A configured global outranks the built-in lane default on purpose --
        # setting provider_preferences and having a lane quietly ignore it is
        # exactly the surprise that costs an afternoon.
        raw_orchestration = raw if isinstance(raw, dict) else {}
        user_global = isinstance(raw_orchestration.get("provider_preferences"), dict)
        for lane in ROUTING_LANES:
            key = f"{lane}_provider_preferences"
            lane_block = raw_orchestration.get(key)
            if isinstance(lane_block, dict):
                merged[key] = dict(lane_block)
            elif user_global:
                merged[key] = dict(merged["provider_preferences"])
            else:
                built_in = merged.get(key)
                merged[key] = dict(
                    built_in if isinstance(built_in, dict)
                    else merged["provider_preferences"]
                )

        try:
            rounds = int(merged.get("recon_max_rounds", 16))
        except (TypeError, ValueError):
            rounds = 16
        merged["recon_max_rounds"] = max(1, min(rounds, 40))
        return merged

    def get_integrations_config(self) -> Dict[str, Any]:
        """Get integrations configuration."""
        defaults = {
            "shannon": {"path": ""},
        }
        config = self.data.get("integrations", {})
        return {**defaults, **config} if config else defaults

    def get_mcp_servers_config(self) -> Dict[str, Any]:
        """Return the configured MCP servers as a name -> spec mapping.

        Empty by default so the client stays inert until the user adds a
        server. Field-level defensive parsing lives in the MCP registry (the
        consumer); this only guarantees a dict of dict-specs is returned.
        """
        raw = self.data.get("mcp_servers", {})
        if not isinstance(raw, dict):
            return {}
        return {
            str(name): spec
            for name, spec in raw.items()
            if isinstance(spec, dict)
        }

    def save(self) -> None:
        """Save configuration to file."""
        with _open_owner_only(self.config_path) as f:
            yaml.dump(self.data, f, default_flow_style=False)
