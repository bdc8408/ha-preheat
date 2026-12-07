"""Coordinator for Preheat integration."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, date, time, timezone
import logging
from typing import Any, TYPE_CHECKING


from homeassistant.core import HomeAssistant, callback

from homeassistant.helpers.issue_registry import async_create_issue, async_delete_issue, IssueSeverity
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util
from homeassistant.const import STATE_ON

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry

from .math_preheat import root_find_duration
from .types import Context, Prediction, Decision
from .units import (
    FAHRENHEIT,
    FAHRENHEIT_SETPOINT_MAX,
    FAHRENHEIT_SETPOINT_MIN,
    detect_climate_unit,
    detect_outdoor_unit,
    detect_sensor_unit,
    fahrenheit_delta_to_celsius,
    fahrenheit_to_celsius,
    hass_temperature_unit,
    to_celsius,
)

from .const import (
    DOMAIN,
    INVALID_TEMP,
    CONF_OCCUPANCY,
    CONF_TEMPERATURE,
    CONF_CLIMATE,
    CONF_OUTDOOR_TEMP,
    CONF_WEATHER_ENTITY,
    CONF_WORKDAY,
    CONF_CALENDAR_ENTITY,
    CONF_ONLY_ON_WORKDAYS,
    CONF_INITIAL_GAIN,
    CONF_EMA_ALPHA,
    CONF_BUFFER_MIN,
    CONF_DONT_START_IF_WARM,
    # CONF_START_GRACE, # Unused

    CONF_AIR_TO_OPER_BIAS,
    CONF_MAX_PREHEAT_HOURS,
    CONF_ARRIVAL_WINDOW_START,
    CONF_ARRIVAL_WINDOW_END,
    CONF_VALVE_POSITION,
    CONF_MOTION_SENSORS,
    CONF_DRIVE_MODE,
    DEFAULT_DRIVE_MODE,
    CONF_HALLWAY_LIGHTS,
    CONF_QUIET_MINUTES,
    DEFAULT_QUIET_MINUTES,
    CONF_AWAY_OFFSET_F,
    DEFAULT_AWAY_OFFSET_F,
    AWAY_SETPOINT_FLOOR_F,
    # Fork (feedback listener): Ben's Yes/No notification responses
    # arrive as `preheat_feedback` events; see _handle_feedback.
    EVENT_PREHEAT_FEEDBACK,
    FEEDBACK_TYPES,
    FEEDBACK_RESPONSES,
    FEEDBACK_LOG_MAX,
    CONF_DEBOUNCE_MIN,
    CONF_PHYSICS_MODE,
    PHYSICS_STANDARD,
    PHYSICS_ADVANCED,
    CONF_COMFORT_MIN,
    CONF_COMFORT_FALLBACK,
    DEFAULT_COMFORT_MIN,
    DEFAULT_COMFORT_FALLBACK,
    # PRESETS, # Replaced by Profiles logic in _get_conf
    DEFAULT_ARRIVAL_WINDOW_START,
    DEFAULT_MAX_COAST_HOURS,
    DEFAULT_ARRIVAL_WINDOW_END,
    DEFAULT_DEBOUNCE_MIN,
    DEFAULT_BUFFER_MIN,
    TARGET_REACHED_TOLERANCE,
    MIN_EXTRAPOLATION_RISE,
    MAX_EXTRAPOLATION_FACTOR,
    DEFAULT_MAX_HOURS,

    ATTR_MODEL_MASS,
    ATTR_MODEL_LOSS,
    ATTR_ARRIVAL_HISTORY,
    # V3
    CONF_HEATING_PROFILE,
    HEATING_PROFILES,
    PROFILE_RADIATOR_NEW,
    # Forecast V2.4
    CONF_USE_FORECAST,
    CONF_RISK_MODE,
    RISK_BALANCED,
    # Optimal Stop
    CONF_ENABLE_OPTIMAL_STOP,
    CONF_STOP_TOLERANCE,
    CONF_MAX_COAST_HOURS,
    VALVE_HEATING_THRESHOLD,
    OS_REASON_NO_TEMPERATURE,
    NO_TEMP_ERROR_THRESHOLD,
    # V3 Provider Constants
    PROVIDER_SCHEDULE,
    PROVIDER_LEARNED,
    PROVIDER_MANUAL,
    PROVIDER_NONE,
    SCHEMA_VERSION,
    KEY_EVALUATED_AT,
    KEY_PROVIDER_SELECTED,
    KEY_PROVIDER_CANDIDATES,
    KEY_PROVIDERS_INVALID,
    KEY_GATES_FAILED,
    KEY_GATE_INPUTS,
    GATE_FAIL_MANUAL,
    GATE_MIN_SAVINGS_MIN,
    GATE_MIN_TAU_CONF,
    GATE_MIN_PATTERN_CONF,
    FROST_PROTECTION_TEMP,
    FROST_HYSTERESIS,
    STARTUP_GRACE_SEC,
    WINDOW_OPEN_GRADIENT,
    WINDOW_OPEN_TIME,
    WINDOW_COOLDOWN_MIN,
    BLOCKED_PREHEAT_GRACE_MIN
)

from .planner import PreheatPlanner
from .patterns import MIN_CLUSTER_POINTS
from .physics import ThermalPhysics, ThermalModelData
from .schedule_learner import ScheduleLearner, day_type_for
from .thermal_learner import ThermalLearner, MIN_DELTA_K
from .history_buffer import RingBuffer, DeadtimeAnalyzer, HistoryPoint
from .history_backfill import (
    ClimateSample,
    attach_outdoor,
    reconstruct_sessions,
)
from .weather_service import WeatherService
from .optimal_stop import OptimalStopManager
from .cooling_analyzer import CoolingAnalyzer
from .providers import (
    ScheduleProvider,
    LearnedDepartureProvider,
    ProviderDecision
)
from .diagnostics import DiagnosticsManager
from .session_manager import SessionManager


_LOGGER = logging.getLogger(__name__)

STORAGE_VERSION = 4 
STORAGE_KEY_TEMPLATE = "preheat.{}"

# Fork (v2.14.2, passive thermal learning): a blueprint-driven warm-up
# only counts as ended once the burner has been off for this long
# (covers the fan run-on after a heating call ends).
PASSIVE_NON_HEATING_GRACE_MIN = 5.0
# A setpoint move larger than this ends the current warm-up session
# (the next cycle opens a fresh one from the current temperature).
PASSIVE_SETPOINT_CHANGE_K = 0.5
# Fork (v2.14.3, thermal history backfill): how far back the one-time
# backfill reads recorder history, and the defensive cap on climate
# states (about 500/day are expected; the cap is ~4x headroom).
BACKFILL_DAYS = 10
BACKFILL_MAX_STATES = 20000
# Fork (v2.14.4, backfill re-run): the backfill logic version stored
# in the store. The v2.14.3 backfill stored no version (implicitly 0);
# bump this constant whenever the backfill or its guards change so a
# versioned re-run fires once on the next restart.
BACKFILL_VERSION = 1
# Fork (v2.14.4): the backfill's non-heating grace. The furnace cycles
# off mid-warm-up, so the 5-minute live grace shreds real warm-ups;
# the backfill (which sees the whole window) waits 15 minutes before
# concluding a warm-up ended. The live observer keeps 5 minutes.
BACKFILL_NON_HEATING_GRACE_MIN = 15.0

def _next_time_of_day(now: datetime, minutes: int) -> datetime:
    """Next datetime at ``minutes`` since local midnight.

    ``minutes`` may exceed 1440 (e.g. a 01:30 bedtime is 1530 minutes
    from the evening's midnight). If the time already passed today, the
    next day's occurrence is returned.
    """
    days_ahead, mins = divmod(minutes, 24 * 60)
    target_date = now.date() + timedelta(days=days_ahead)
    candidate = datetime.combine(
        target_date, time(mins // 60, mins % 60), tzinfo=now.tzinfo
    )
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


@dataclass(frozen=True)
class PreheatData:
    """Class to hold coordinator data."""
    preheat_active: bool
    next_start_time: datetime | None
    operative_temp: float | None
    target_setpoint: float
    next_arrival: datetime | None
    
    # Debug / Sensor Attributes
    predicted_duration: float
    mass_factor: float
    loss_factor: float
    learning_active: bool
    schedule_summary: dict[str, str] | None = None
    departure_summary: dict[str, str] | None = None
    valve_signal: float | None = None
    window_open: bool = False
    outdoor_temp: float | None = None
    last_comfort_setpoint: float | None = None
    deadtime: float = 0.0 # V3
    is_occupied: bool = False # V2.9
    lead_time: float = 0.0  # predicted_duration + buffer (capped), minutes before arrival
    
    # Scheduled Stop
    next_departure: datetime | None = None
    
    # Optimal Stop V2.5
    optimal_stop_active: bool = False
    optimal_stop_time: datetime | None = None
    stop_reason: str | None = None
    savings_total: float = 0.0
    savings_remaining: float = 0.0
    coast_tau: float = 0.0
    tau_confidence: float = 0.0

    # v2.6 Multi-Modal Pattern Data
    pattern_type: str | None = None
    pattern_confidence: float = 0.0
    pattern_stability: float = 0.0
    detected_modes: dict[str, int] | None = None
    fallback_used: bool = False
    
    # v3.0 Trace
    decision_trace: dict[str, Any] | None = None
    
    # v2.9 Logic
    hvac_action: str | None = None
    hvac_mode: str | None = None
    start_source: str = "none"

    # Fork Phase 4: learned schedule + explicit thermal model (DRIVE mode
    # — Ben, Nov 10; the learned signals drive the blueprint's occupancy /
    # sleep / wake inputs). Away mode overrides them while active.
    learned_occupancy_prob: float = 0.0
    learned_next_arrival: datetime | None = None
    learned_next_departure: datetime | None = None
    learned_wake_time: datetime | None = None
    learned_bedtime_time: datetime | None = None
    learned_schedule_confidence: float = 0.0
    learned_schedule_suggestion: dict[str, Any] | None = None
    learned_sleeping: bool = False
    learned_wake_window: bool = False
    learned_drive_mode: bool = True
    heating_rate_f_per_h: float | None = None
    cooling_rate_f_per_h: float | None = None
    heat_loss_min_per_f: float | None = None
    thermal_duration_source: str = "physics"
    thermal_episodes: int = 0
    # Fork Phase 4: away mode (Ben, Nov 10). The fork never writes the
    # thermostat; these are signals the blueprint consumes.
    away_mode: bool = False
    away_setback_active: bool = False
    away_preheat: bool = False
    away_setpoint: float | None = None  # °C internally; displayed °F
    away_return_dt: datetime | None = None
    away_return_preheat_start: datetime | None = None

class PreheatingCoordinator(DataUpdateCoordinator[PreheatData]):
    """Coordinator to manage preheating logic."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Initialize coordinator."""
        super().__init__(
            hass,
            _LOGGER,
            name=f"{DOMAIN}_{entry.entry_id}",
            update_interval=timedelta(minutes=1),
            config_entry=entry,
        )
        
        # Calendar Cache
        self._calendar_cache: dict[str, Any] = {
            "last_update": datetime.min.replace(tzinfo=timezone.utc),
            "blocked_dates": set()
        }

        self.entry = entry
        self.device_name = entry.title
        self.house_collector = None
        
        self._store = Store(hass, STORAGE_VERSION, STORAGE_KEY_TEMPLATE.format(entry.entry_id))
        
        # Core Modules
        self.planner = PreheatPlanner()
        # V3: Init Buffer and Analyzer
        self.history_buffer = RingBuffer(capacity=360) # 6 hours
        self.deadtime_analyzer = DeadtimeAnalyzer()
        
        # V2.5: Optimal Stop
        self.optimal_stop_manager = OptimalStopManager(hass)
        self.cooling_analyzer = CoolingAnalyzer()

        # Fork Phase 4: schedule learning + explicit thermal model.
        # DRIVE mode (Ben, Nov 10): the learned signals drive the
        # blueprint's occupancy / sleep / wake inputs.
        self.schedule_learner = ScheduleLearner(
            quiet_minutes=self._quiet_minutes()
        )
        self.thermal_learner = ThermalLearner()
        # Fork Phase 4: away mode (Ben, Nov 10). Persisted in the store
        # (unlike the manual hold): a trip lasts days and a restart must
        # not silently cancel it and heat an empty house.
        self.away_mode: bool = False
        self.away_return_dt: datetime | None = None
        # Fork (feedback listener): whether the current away period was
        # rejected by Ben's notification response ('no' to an away-mode
        # alert). A rejected away period is not a learning episode.
        # Reset whenever away mode is toggled (a new trip starts).
        self._away_rejected: bool = False
        # Fork (feedback listener): bounded log of Ben's Yes/No
        # notification responses, persisted for auditability.
        self._feedback_log: list[dict] = []
        self.session_resolver = None
        self._last_cooling_analysis = None
        self.tau_revalidated = False
        self._last_savings_update = None
        
        # V3.0: Providers & Arbitration
        self.hold_active = False
        
        # V2.8: Session State Machine
        debounce_min = self._get_conf(CONF_DEBOUNCE_MIN, DEFAULT_DEBOUNCE_MIN)
        self.session_manager = SessionManager(debounce_min, self)
        
        self.schedule_provider = ScheduleProvider(hass, entry, self.optimal_stop_manager)
        
        gate_thresholds = {
            "savings_min": GATE_MIN_SAVINGS_MIN,
            "tau_conf_min": GATE_MIN_TAU_CONF,
            "pattern_conf_min": GATE_MIN_PATTERN_CONF
        }
        self.learned_provider = LearnedDepartureProvider(self.planner, gate_thresholds)
        

        
        # Init Physics with minimal default until loaded
        self.physics = ThermalPhysics()
        
        # Internal store for non-physics meta-data (like migration versions)
        self.extra_store_data = {}
        
        # State
        self._preheat_started_at: datetime | None = None
        self._start_temp: float | None = None
        # Moment/temperature at which the current run reached the target (None = not yet)
        self._target_reached_at: datetime | None = None
        self._target_reached_temp: float | None = None
        # Fork (v2.14.2, passive thermal learning): the currently
        # observed blueprint-driven warm-up, if any. In-memory only:
        # a restart mid-session just loses that one episode.
        # Shape: {start_ts, start_temp_c, target_c, outdoor_sum_c,
        # outdoor_n, non_heating_since}.
        self._passive_warmup: dict | None = None
        self._passive_episodes: int = 0
        # Fork (v2.14.3, thermal history backfill): one-time bootstrap
        # that learns the thermal model from recorder history instead
        # of waiting for future warm-ups. The flag persists in the
        # store so it never re-runs on later restarts; the cutoff is
        # captured when the backfill is scheduled, so sessions closing
        # after it belong to the live observer, never to the backfill.
        self._backfill_done: bool = False
        # Fork (v2.14.4): the backfill logic version that last ran
        # (stored in the store; v2.14.3 stored no version, so it
        # reads as 0). The backfill runs when this is below
        # BACKFILL_VERSION, so a fixed backfill re-runs once after
        # an upgrade instead of being blocked forever by the flag.
        self._backfill_version: int = 0
        self._backfill_cutoff: datetime | None = None
        # self._occupancy_on_since: datetime | None = None # Moved to SessionManager
        self._preheat_active: bool = False
        self._frost_active: bool = False # Safety override (v2.9.1)
        self._last_opt_active: bool = False # Track edge for events
        self.enable_active: bool = True # Master Switch
        self._last_comfort_setpoint: float | None = None
        
        # Window Detection State
        self._prev_temp: float | None = None
        self._prev_temp_time: datetime | None = None
        self._window_open_detected: bool = False
        self._external_inhibit: bool = False # Init to prevent AttributeError
        self._window_cooldown_counter: int = 0
        # Arrival whose preheat was suppressed by a temporary block;
        # retained briefly so clearing the block can still late-start.
        self._blocked_preheat_event: datetime | None = None
        
        # V2.9.1: Fix Zero Duration Glitch
        self._last_predicted_duration: float = 0.0
        
        # Caching
        self._cached_outdoor_temp: float = 10.0
        self._last_weather_check: datetime | None = None
        self._outdoor_is_real: bool = False
        self._last_real_outdoor_ts: datetime | None = None
        self.weather_service: WeatherService | None = None
        weather_entity = self._get_conf(CONF_WEATHER_ENTITY)
        if weather_entity:
            from .weather_service import WeatherService
            # Get Risk Mode for Forecast
            # risk_mode = self._get_conf(CONF_RISK_MODE, RISK_BALANCED)
            # WeatherService does not accept risk_mode currently.
            self.weather_service = WeatherService(hass, weather_entity)
        
        # Shadow Metrics (In-Memory)
        self._shadow_metrics = {
            "safety_violations": 0,
            "cumulative_shadow_savings": 0.0,
            "simulated_error_count": 0
        }
        
        # Logging state
        self._last_shadow_log_state: bool = False
        
        self._startup_time = dt_util.utcnow()
        
        # Diagnostics Persistence (v2.9.1)
        # Moved to DiagnosticsManager, but we need to load it.
        # Temp store for migration if needed, but Manager handles it.
        self.diagnostics = DiagnosticsManager(hass, entry, self)
        
        self.decision_trace = {}
        self._consecutive_failures = 0
        self._consecutive_readiness_errors = 0
        
        self.bootstrap_done = False

        


        self._setup_listeners()
        


    @property
    def window_open_detected(self) -> bool:
        return self._window_open_detected

    def _retained_blocked_event(
        self, now: datetime, is_occupied: bool
    ) -> datetime | None:
        """Blocked arrival still eligible for a late preheat start."""
        event = self._blocked_preheat_event
        if event is None:
            return None
        if is_occupied or now > event + timedelta(
            minutes=BLOCKED_PREHEAT_GRACE_MIN
        ):
            self._blocked_preheat_event = None
            return None
        return event

    def _ha_temperature_unit(self) -> str | None:
        """Home Assistant's configured temperature unit, if determinable."""
        return hass_temperature_unit(self.hass)

    def _migrate_stored_setpoint(self, climate_state=None) -> None:
        """Convert a persisted comfort setpoint that upstream stored in °F.

        Upstream v2.12.2 saved the raw climate setpoint, so a Fahrenheit
        thermostat persisted 71 (meaning 71°F) instead of 21.7°C. Convert it
        once, in place, and log it. Never silently keep it or discard it.
        Idempotent: after conversion the value is <= 30°C and the range
        check below returns early on later calls.
        """
        stored = self._last_comfort_setpoint
        if stored is None:
            return
        try:
            value = float(stored)
        except (TypeError, ValueError):
            return
        if not (FAHRENHEIT_SETPOINT_MIN <= value <= FAHRENHEIT_SETPOINT_MAX):
            return  # Not a plausible Fahrenheit comfort setpoint; leave it.
        unit = None
        if climate_state is not None:
            unit = detect_climate_unit(
                climate_state.attributes, self._ha_temperature_unit()
            )
        else:
            climate_entity = self._get_conf(CONF_CLIMATE)
            if climate_entity:
                state = self.hass.states.get(climate_entity)
                if state is not None:
                    unit = detect_climate_unit(
                        state.attributes, self._ha_temperature_unit()
                    )
        if unit == FAHRENHEIT:
            converted = round(fahrenheit_to_celsius(value), 1)
            _LOGGER.warning(
                "[%s] Migrating stored comfort setpoint %.1f°F -> %.1f°C "
                "(persisted by unit-blind upstream)",
                self.device_name,
                value,
                converted,
            )
            self._last_comfort_setpoint = converted

    def _get_conf(self, key: str, default: Any = None) -> Any:
        """Get config value from options, falling back to Profile > defaults."""
        options = self.entry.options
        
        # 1. Direct Options (Expert Overrides or Configured values)
        if key in options:
             return options[key]
        if key in self.entry.data:
             return self.entry.data[key]
             
        # 2. Dynamic Defaults from Profile (V3) / Context (Action 2.3)
        profile_key = options.get(CONF_HEATING_PROFILE, self.entry.data.get(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW))
        profile = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
        
        # Action 2.3: Config Cleanup - Map Legacy Keys to Profile/Context
        
        # Physics / Weather
        if key == CONF_PHYSICS_MODE or key == CONF_USE_FORECAST:
            # Auto-enable Advanced Physics if Weather Entity is configured
            if self.entry.data.get(CONF_WEATHER_ENTITY) or self.entry.options.get(CONF_WEATHER_ENTITY):
                 return PHYSICS_ADVANCED if key == CONF_PHYSICS_MODE else True
            return PHYSICS_STANDARD if key == CONF_PHYSICS_MODE else False
            
        # Tuning Parameters (From Profile)
        if key == CONF_BUFFER_MIN and "buffer" in profile:
             return profile["buffer"]
        if key == CONF_MAX_PREHEAT_HOURS and "max_duration" in profile:
             return profile["max_duration"]
        if key == CONF_INITIAL_GAIN and "default_mass" in profile:
             return profile["default_mass"]
        if key == CONF_MAX_COAST_HOURS and "default_coast" in profile:
             # N4: Binding to default_coast is a conscious conservative safety boundary (not a bug)
             return profile.get("default_coast", DEFAULT_MAX_COAST_HOURS)

        # Hardcoded Best Practices (Removal of Expert Tweaks)
        if key == CONF_RISK_MODE: return RISK_BALANCED
        if key == CONF_EMA_ALPHA: return 0.3
        if key == CONF_STOP_TOLERANCE: return 0.5
        if key == CONF_DONT_START_IF_WARM: return True
        if key == CONF_AIR_TO_OPER_BIAS: return 0.0
             
        # 3. Fallback to code defaults
        return default


    def _get_buffer_minutes(self) -> float:
        """Configured comfort buffer in minutes (profile default, clamped to 0..60)."""
        try:
            value = float(self._get_conf(CONF_BUFFER_MIN, DEFAULT_BUFFER_MIN))
        except (TypeError, ValueError):
            value = float(DEFAULT_BUFFER_MIN)
        return max(0.0, min(60.0, value))

    def _sync_thermal_learner(self) -> None:
        """Pull deadtime / loss / cooling-tau into the explicit thermal model."""
        self.thermal_learner.sync(
            deadtime_min=self.physics.deadtime,
            loss_factor_min_per_k=self.physics.loss_factor,
            cooling_tau_hours=self.cooling_analyzer.learned_tau,
            cooling_confidence=self.cooling_analyzer.confidence,
        )

    async def async_load_data(self) -> None:
        """Load learned data from storage."""
        try:
            data = await self._store.async_load()
            if not data: data = {}
            
            if data:
                # Load History
                history = data.get(ATTR_ARRIVAL_HISTORY, {})
                # Migration from v1 keys if v2 missing?
                # Legacy v1 warning removed (Architecture Professionalization)

                
                # v2.9.0 Fix: Include departure data (key "888") in planner initialization
                # The planner's _load_history() expects "888" key in the passed dict.
                if "888" in data:
                    history["888"] = data["888"]
                
                self.planner = PreheatPlanner(history)
                
                # Fix: Update Provider's reference to the new planner object
                self.learned_provider.planner = self.planner
                
                # Load Physics
                mass_factor = None
                # Legacy 'learned_gain' [min/K] maps directly to v2 'mass_factor' [min/K].
                if "learned_gain" in data:
                    try:
                        lg = float(data["learned_gain"])
                        mass_factor = max(1.0, min(120.0, lg))
                        _LOGGER.info("Migrated legacy gain %.2f to mass_factor.", lg)
                    except ValueError: pass

                mass = data.get(ATTR_MODEL_MASS, mass_factor if mass_factor is not None else data.get("learned_gain")) # Fallback
                # If we fallback to Gain, mass roughly equals Gain. Loss depends on defaults.
                
                # Get Configured Parameters
                profile_key = self._get_conf(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW)
                profile_data = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
                mass = data.get(ATTR_MODEL_MASS, mass_factor if mass_factor is not None else profile_data["default_mass"])

                p_data = ThermalModelData(
                    mass_factor=mass,
                    loss_factor=data.get(ATTR_MODEL_LOSS, 5.0), # Default
                    sample_count=data.get("sample_count", 0),
                    avg_error=data.get("avg_error", 0.0),
                    deadtime=data.get("deadtime", 0.0),
                    # Fork Phase 8: whether the deadtime was measured
                    # by the analyzer (persists via _get_data_for_storage).
                    deadtime_measured=bool(data.get("deadtime_measured", False)),
                ) if mass is not None or ATTR_MODEL_LOSS in data else None
                
                learning_rate = self._get_conf(CONF_EMA_ALPHA, 0.1)
                
                self.physics = ThermalPhysics(
                    data=p_data,
                    profile_data=profile_data,
                    learning_rate=learning_rate
                )
                
                # V2.5 Load Cooling Data
                if "model_cooling_tau" in data:
                    loaded_tau = data["model_cooling_tau"]
                    loaded_conf = data.get("cooling_confidence", 0.0)
                    self.tau_revalidated = data.get("tau_revalidated", False)
                    
                    if not self.tau_revalidated:
                        if not (0.5 <= loaded_tau <= 48.0):
                            _LOGGER.info("Revalidating alt-tau: loaded tau %.2fh is outside sanity bounds [0.5, 48.0], clamping to profile default", loaded_tau)
                            loaded_tau = profile_data.get("default_coast", 4.0)
                            loaded_conf = loaded_conf * 0.5
                        self.tau_revalidated = True
                else:
                    loaded_tau = profile_data.get("default_coast", 4.0)
                    loaded_conf = 0.0
                    self.tau_revalidated = True
                
                self.cooling_analyzer.learned_tau = loaded_tau
                self.cooling_analyzer.confidence = loaded_conf

                # Fork Phase 4: restore learned schedule + thermal model.
                self.schedule_learner = ScheduleLearner.from_dict(
                    data.get("schedule_learning")
                )
                self.thermal_learner = ThermalLearner.from_dict(
                    data.get("thermal_learning")
                )
                self._sync_thermal_learner()
                # The stored quiet window is from the previous config;
                # the current option wins.
                self._sync_quiet_minutes()
                
                # Load Shadow Savings
                self._shadow_metrics["cumulative_shadow_savings"] = data.get("cumulative_shadow_savings", 0.0)
                
                # V2.9.1 Load Diagnostics Data
                # V2.9.1 Load Diagnostics Data
                loaded_diag = data.get("diagnostics", {})
                if loaded_diag:
                     # Merge to preserve defaults/types
                     self.diagnostics.load_data(loaded_diag)
                
                self._last_comfort_setpoint = data.get("last_comfort_setpoint")

                # Fork (v2.13.0-fork.1): migrate a comfort setpoint
                # persisted in °F by the unit-blind upstream. Best effort
                # here; _get_target_setpoint() migrates again before use
                # if the climate state was not available yet.
                self._migrate_stored_setpoint()
                
                # --- Smart Migration v2.7.1 ---
                # Check Physics Version
                physics_version = data.get("physics_version", 1)
                
                if physics_version < 2:
                    _LOGGER.warning("Migrating Thermal Model to Physics v2 (removing scaler artifact)")
                    
                    # 1. Preserve Mass Factor (It was valid/independent)
                    # 2. Reset Loss Factor (It was calibrated to dt_in/2 scaler, now invalid)
                    profile_key = self._get_conf(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW)
                    profile_data = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
                    default_loss = profile_data.get("default_loss", 5.0)
                    
                    old_loss = self.physics.loss_factor
                    self.physics.loss_factor = default_loss
                    # Slight penalty to reduce confidence, but preserve learning progress
                    # (User had X samples, now X-2 but mass_factor stays valid)
                    self.physics.sample_count = max(0, self.physics.sample_count - 2)
                    
                    _LOGGER.info(f"Migration: Mass {self.physics.mass_factor:.2f} kept. Loss {old_loss:.2f} -> {default_loss:.2f} reset.")
                    
                    # Create Repair Issue (Informational)
                    async_create_issue(
                        self.hass,
                        DOMAIN,
                        f"physics_partial_reset_{self.entry.entry_id}",
                        is_fixable=False,
                        is_persistent=True,
                        severity=IssueSeverity.WARNING,
                        translation_key="physics_partial_reset",
                        translation_placeholders={
                            "samples": str(self.physics.sample_count),
                            "learn_more_url": "https://github.com/Ecronika/ha-preheat/releases/tag/v2.7.1",
                            "name": self.device_name
                        },
                        learn_more_url="https://github.com/Ecronika/ha-preheat/releases/tag/v2.7.1"
                    )
                    
                    # Mark as Migrated
                    self.extra_store_data["physics_version"] = 2
                    # IMPORTANT: Save immediately to prevent re-running migration (and double penalty) on crash/restart
                    await self._async_save_data()
                else:
                    self.extra_store_data["physics_version"] = physics_version
            else:
                # Fresh install (no stored data): start from the heating profile defaults,
                # not the generic placeholder model created in __init__.
                profile_key = self._get_conf(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW)
                profile_data = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
                self.physics = ThermalPhysics(
                    profile_data=profile_data,
                    learning_rate=self._get_conf(CONF_EMA_ALPHA, 0.1),
                )
                self.cooling_analyzer.learned_tau = profile_data.get("default_coast", 4.0)
                self.cooling_analyzer.confidence = 0.0
                self.tau_revalidated = True

            # Load Enable State (Default True)
            self.enable_active = data.get("enable_active", True)

            # Fork Phase 4: away mode (persisted; a restart must not
            # silently cancel a trip and heat an empty house).
            self.away_mode = bool(data.get("away_mode", False))
            # Fork (feedback listener): whether the current away period
            # was rejected by Ben, plus the bounded feedback log.
            self._away_rejected = bool(data.get("away_rejected", False))
            feedback_log = data.get("feedback_log")
            if isinstance(feedback_log, list):
                self._feedback_log = [
                    entry for entry in feedback_log if isinstance(entry, dict)
                ][-FEEDBACK_LOG_MAX:]
            else:
                self._feedback_log = []
            away_return = data.get("away_return")
            self.away_return_dt = None
            if isinstance(away_return, str):
                try:
                    parsed = datetime.fromisoformat(away_return)
                    if parsed.tzinfo is None:
                        # A stored return without a timezone cannot be
                        # compared safely; ignore it rather than crash
                        # the update cycle on a naive/aware mismatch.
                        _LOGGER.warning(
                            "Ignoring timezone-naive stored away_return: %s",
                            away_return,
                        )
                    elif parsed > dt_util.now():
                        self.away_return_dt = parsed
                except ValueError:
                    _LOGGER.warning("Ignoring unparseable stored away_return: %s", away_return)
            
            # Load Bootstrap State FIRST (before scheduling timer)
            self.bootstrap_done = data.get("bootstrap_done", False)
            # Fork (v2.14.3): one-time thermal history backfill flag.
            self._backfill_done = bool(data.get("backfill_done", False))
            # Fork (v2.14.4): the backfill logic version that last
            # ran. v2.14.3 stored no version, so a store from that
            # release reads as 0 and the fixed backfill re-runs once.
            try:
                self._backfill_version = int(data.get("backfill_version", 0))
            except (TypeError, ValueError):
                self._backfill_version = 0

            # v2.9.0 Fix: If bootstrap claimed done, but departures missing (e.g. key counting bug), reset it.
            if self.bootstrap_done:
                 # v2.9.2: Require at least MIN_CLUSTER_POINTS points (Cluster Minimum). 
                 # If we have < MIN_CLUSTER_POINTS points, the Summary shows "-", so we should scan for more.
                 has_departures = any(len(entries) >= MIN_CLUSTER_POINTS for entries in self.planner.history_departure.values())
                 if not has_departures:
                      _LOGGER.info("Bootstrap claimed done, but data sparse (< 3 points). Resetting flag to force retry.")
                      self.bootstrap_done = False

            # v2.9.2: Retroactive Bootstrap (Auto-Scan)
            # Schedule scan ONLY if bootstrap is not done (after loading from storage)
            if not self.bootstrap_done:
                 # Short delay to let HA fully initialize before querying recorder
                 _LOGGER.info("[%s] History scan will start in 30 seconds...", self.device_name)
                 self.hass.loop.call_later(30, lambda: self.hass.async_create_task(self._check_bootstrap()))

            # Fork (v2.14.3): schedule the one-time thermal history
            # backfill. Same 30 s delay as the arrival bootstrap so the
            # recorder is ready. The cutoff is captured now: sessions
            # closing after it belong to the live observer, never to
            # the backfill. Runs even for a fresh install (empty
            # store), which is the install with no episodes at all.
            # Fork (v2.14.4): versioned — a store whose recorded
            # version is older than BACKFILL_VERSION re-runs once, so
            # a fixed backfill is not blocked forever by the flag.
            if self._backfill_version < BACKFILL_VERSION:
                self._backfill_cutoff = dt_util.utcnow()
                self.hass.loop.call_later(
                    30, lambda: self.hass.async_create_task(self._backfill_thermal_history())
                )
                
        except Exception:
            _LOGGER.exception("Failed loading data")
            await self._async_save_data()

    def _get_data_for_storage(self) -> dict:
        """Prepare data for storage (sync helper)."""
        data_physics = self.physics.to_dict()
        data_planner = self.planner.to_dict()
        
        return {
            "schema_version": SCHEMA_VERSION,
            "physics_version": self.extra_store_data.get("physics_version", 2),
            ATTR_ARRIVAL_HISTORY: data_planner,
            ATTR_MODEL_MASS: data_physics["mass_factor"],
            ATTR_MODEL_LOSS: data_physics["loss_factor"],
            "sample_count": data_physics["sample_count"],
            "avg_error": data_physics.get("avg_error", 0.0),
            "last_comfort_setpoint": self._last_comfort_setpoint,
            # V2.5
            "model_cooling_tau": self.cooling_analyzer.learned_tau,
            "cooling_confidence": self.cooling_analyzer.confidence,
            "tau_revalidated": self.tau_revalidated,
            "cumulative_shadow_savings": self._shadow_metrics.get("cumulative_shadow_savings", 0.0),
            "enable_active": self.enable_active,
            # V2.9.1
            "diagnostics": self.diagnostics.data,
            # V2.9.2
            "bootstrap_done": self.bootstrap_done,
            # Fork (v2.14.3): one-time thermal history backfill flag.
            "backfill_done": self._backfill_done,
            # Fork (v2.14.4): the backfill logic version that last ran,
            # and whether the physics deadtime was measured (Phase 8).
            "backfill_version": self._backfill_version,
            "deadtime_measured": data_physics.get("deadtime_measured", False),
            # Fork Phase 4: learned schedule + explicit thermal model.
            "schedule_learning": self.schedule_learner.to_dict(),
            "thermal_learning": self.thermal_learner.to_dict(),
            # Fork Phase 4: away mode (persisted across restarts).
            "away_mode": self.away_mode,
            "away_return": self.away_return_dt.isoformat() if self.away_return_dt else None,
            # Fork (feedback listener): whether the current away period
            # was rejected, and the bounded Yes/No feedback log.
            "away_rejected": self._away_rejected,
            "feedback_log": self._feedback_log[-FEEDBACK_LOG_MAX:],
        }

    async def _async_save_data(self) -> None:
        """Save learned data to storage."""
        try:
            if self._consecutive_readiness_errors >= NO_TEMP_ERROR_THRESHOLD:
                stored_data = await self._store.async_load()
                if stored_data is None:
                    stored_data = {}
                # N2: only update non-thermal fields when there is no temperature data
                stored_data["schema_version"] = SCHEMA_VERSION
                stored_data["physics_version"] = self.extra_store_data.get("physics_version", 2)
                stored_data[ATTR_ARRIVAL_HISTORY] = self.planner.to_dict()
                stored_data["bootstrap_done"] = self.bootstrap_done
                # Fork (v2.14.3): keep the backfill flag in the partial
                # save too, or a no-temperature save would drop it and
                # the backfill would run again on the next restart.
                stored_data["backfill_done"] = self._backfill_done
                # Fork (v2.14.4): same for the backfill version, or a
                # partial save would lose the version and re-run it.
                stored_data["backfill_version"] = self._backfill_version
                stored_data["enable_active"] = self.enable_active
                stored_data["diagnostics"] = self.diagnostics.data
                stored_data["cumulative_shadow_savings"] = self._shadow_metrics.get("cumulative_shadow_savings", 0.0)
                # Fork Phase 4: keep learned state even when temperature data is missing.
                stored_data["schedule_learning"] = self.schedule_learner.to_dict()
                stored_data["thermal_learning"] = self.thermal_learner.to_dict()
                # Fork Phase 4: away mode is non-thermal state; keep it too.
                stored_data["away_mode"] = self.away_mode
                stored_data["away_return"] = self.away_return_dt.isoformat() if self.away_return_dt else None
                # Fork (feedback listener): keep the rejection flag and log.
                stored_data["away_rejected"] = self._away_rejected
                stored_data["feedback_log"] = self._feedback_log[-FEEDBACK_LOG_MAX:]
                
                await self._store.async_save(stored_data)
                return

            data = self._get_data_for_storage()
            await self._store.async_save(data)
        except Exception as err:
            _LOGGER.error("Failed to save preheat data: %s", err)

    # Diagnostics moved to bottom to be near post_update_tasks




    async def _check_bootstrap(self) -> None:
        """Run retroactive history scan if needed (bootstrap)."""
        # v2.9.0 Fix: Force check for missing departures even if bootstrap was done before
        # This ensures users upgrading from v2.8 (or broken v2.9) get the retroactive scan.
        has_departures = any(len(entries) >= MIN_CLUSTER_POINTS for entries in self.planner.history_departure.values())
        if self.bootstrap_done and has_departures:
            return
            
        _LOGGER.debug("Checking Retroactive Bootstrap status...")
        
        # 1. Migration Safety Check (Legacy V1/V2 Logic Removed)
        # If we have ANY existing data, we assume the user has been running the system
        # and doesn't need a full history rescan (which takes time).
        has_v3 = len(self.planner.history) > 0
        
        if has_v3:
             # v2.9.0 Fix: If we have Arrivals but NO Departures, force a scan anyway.
             has_departures = any(len(entries) >= MIN_CLUSTER_POINTS for entries in self.planner.history_departure.values())
             if not has_departures:
                 _LOGGER.info("Existing Arrivals found, but sparse/missing Departures. Forcing Retroactive Scan...")
             else:
                 _LOGGER.info("Existing learning data detected. Marking Bootstrap as DONE (Skipping scan).")
                 self.bootstrap_done = True
                 await self._async_save_data()
                 return

        # 2. Fresh Install - Run Scan
        _LOGGER.info("First Run Detected (No History). Starting automatic history scan...")
        try:
             await self.scan_history_from_recorder()
             self.bootstrap_done = True
             await self._async_save_data()
             _LOGGER.info("Bootstrap Complete.")
        except Exception as e:
             _LOGGER.error("Bootstrap Scan failed (will retry next reboot): %s", e)
             return


    def _parse_time_to_minutes(self, time_str: str, default_str: str) -> int:
        try:
            t = datetime.strptime(str(time_str), "%H:%M:%S").time()
            return t.hour * 60 + t.minute
        except ValueError:
            t = datetime.strptime(default_str, "%H:%M:%S").time()
            return t.hour * 60 + t.minute

    async def scan_history_from_recorder(self) -> None:
        """Analyze past 28 days of occupancy (Silent)."""
        occupancy_entity = self._get_conf(CONF_OCCUPANCY)
        if not occupancy_entity: return

        _LOGGER.info("Starting historical analysis for %s...", occupancy_entity)
        _LOGGER.debug("DEBUG: Analyzing past 90 days for %s", occupancy_entity)
        try:
            from homeassistant.components.recorder import history, get_instance
            # Analyze up to 90 days (approx 3 months) to capture long-term parity patterns
            # Note: HA default is 10 days, but advanced users often have more.
            start_date = dt_util.utcnow() - timedelta(days=90)
            
            history_data = await get_instance(self.hass).async_add_executor_job(
                history.get_significant_states,
                self.hass,
                start_date,
                None,
                [occupancy_entity]
            )
            
            if not history_data or occupancy_entity not in history_data:
                return

            states = history_data[occupancy_entity]
            win_start_str = self._get_conf(CONF_ARRIVAL_WINDOW_START, DEFAULT_ARRIVAL_WINDOW_START)
            win_end_str = self._get_conf(CONF_ARRIVAL_WINDOW_END, DEFAULT_ARRIVAL_WINDOW_END)
            win_start_min = self._parse_time_to_minutes(win_start_str, DEFAULT_ARRIVAL_WINDOW_START)
            win_end_min = self._parse_time_to_minutes(win_end_str, DEFAULT_ARRIVAL_WINDOW_END)

            count_arrival = 0
            count_departure = 0
            _LOGGER.debug("DEBUG: Found %d raw states. Processing...", len(states))
            prev_state = None
            for state in states:
                local_dt = dt_util.as_local(state.last_changed)
                current_minutes = local_dt.hour * 60 + local_dt.minute
                
                if prev_state is not None:
                    if prev_state != STATE_ON and state.state == STATE_ON:
                        # Basic window filter for arrivals
                        if win_start_min <= current_minutes <= win_end_min:
                            self.planner.record_arrival(local_dt)
                            count_arrival += 1
                    elif prev_state == STATE_ON and state.state != STATE_ON: # OFF, UNAVAILABLE (End of session)
                        # Departures don't need window filtering (or maybe minimal?)
                        # record_departure handles deduplication logic internally
                        self.planner.record_departure(local_dt)
                        count_departure += 1
                
                prev_state = state.state
            
            if count_arrival > 0 or count_departure > 0:
                _LOGGER.info("Identified %d arrival and %d departure events from history.", count_arrival, count_departure)
                await self._async_save_data()
            else:
                 _LOGGER.warning("DEBUG: Scan complete but found 0 events (Arrivals: %d, Departures: %d)", count_arrival, count_departure)

            # Fork Phase 4: feed the same occupancy history into the
            # schedule learner (per-day slot occupancy), so the learned
            # routine starts from real days instead of only the prior.
            try:
                pairs = [
                    (dt_util.as_local(s.last_changed), s.state) for s in states
                ]
                before = self.schedule_learner.days_of_data
                self.schedule_learner.ingest_state_history(pairs)
                _LOGGER.info(
                    "Schedule learning backfill: %d days of occupancy history "
                    "(%d days before)",
                    self.schedule_learner.days_of_data - before,
                    before,
                )
            except Exception as e:
                _LOGGER.warning("Schedule learning backfill failed: %s", e)

            await self._backfill_motion_history(start_date)
            # Fork Phase 4 (drive update): backfill the holistic quiet
            # signal from media + hallway-light history so bedtime/wake
            # learning starts from real days, not just motion.
            await self._backfill_quiet_history(start_date)
                
        except Exception as e:
            _LOGGER.error("Error analyzing history: %s", e)

    async def _backfill_motion_history(self, start_date: datetime) -> None:
        """Backfill bedtime/wake learning from hallway-motion history.

        Only runs when motion sensors are configured (CONF_MOTION_SENSORS).
        Without them, bedtime/wake stay at the fixed-schedule prior.
        """
        motion_sensors = self._get_conf(CONF_MOTION_SENSORS) or []
        if not motion_sensors:
            return
        try:
            from homeassistant.components.recorder import history, get_instance

            history_data = await get_instance(self.hass).async_add_executor_job(
                history.get_significant_states,
                self.hass,
                start_date,
                None,
                list(motion_sensors),
            )
            if not history_data:
                return
            motion_times: list[datetime] = []
            for entity_id in motion_sensors:
                for state in history_data.get(entity_id, []):
                    if state.state == STATE_ON:
                        motion_times.append(dt_util.as_local(state.last_changed))
            if motion_times:
                self.schedule_learner.ingest_motion_history(sorted(motion_times))
                _LOGGER.info(
                    "Schedule learning backfill: %d motion events from %d sensor(s)",
                    len(motion_times),
                    len(motion_sensors),
                )
        except Exception as e:
            _LOGGER.warning("Motion history backfill failed: %s", e)

    async def _backfill_quiet_history(self, start_date: datetime) -> None:
        """Backfill the quiet detector from media + hallway-light history.

        Media (all media_player entities, domain-wide) and hallway-light
        "on" events are fed into the learner so bedtime/wake learning
        starts from real days instead of only the prior. Missing entities
        or an empty recorder simply leave the detector with less data;
        the learner degrades to motion-only. Called after the motion
        backfill; sleep derivation is idempotent, so backfill order
        does not double-count.
        """
        try:
            from homeassistant.components.recorder import history, get_instance

            media_ids = self.hass.states.async_entity_ids("media_player")
            light_ids = list(self._get_conf(CONF_HALLWAY_LIGHTS) or [])
            entity_ids = list(media_ids) + light_ids
            if not entity_ids:
                return
            history_data = await get_instance(self.hass).async_add_executor_job(
                history.get_significant_states,
                self.hass,
                start_date,
                None,
                entity_ids,
            )
            if not history_data:
                return
            media_pairs: list[tuple[datetime, bool]] = []
            for entity_id in media_ids:
                for state in history_data.get(entity_id, []):
                    if state.state in ("unavailable", "unknown"):
                        continue
                    media_pairs.append(
                        (dt_util.as_local(state.last_changed), state.state == "playing")
                    )
            if media_pairs:
                self.schedule_learner.ingest_media_history(sorted(media_pairs))
            light_times: list[datetime] = []
            for entity_id in light_ids:
                for state in history_data.get(entity_id, []):
                    if state.state == STATE_ON:
                        light_times.append(dt_util.as_local(state.last_changed))
            if light_times:
                self.schedule_learner.ingest_activity_history(sorted(light_times))
            if media_pairs or light_times:
                _LOGGER.info(
                    "Quiet backfill: %d media state changes, %d hallway-light events",
                    len(media_pairs),
                    len(light_times),
                )
        except Exception as e:
            _LOGGER.warning("Quiet history backfill failed: %s", e)

    def _setup_listeners(self) -> None:
        """Setup event listeners for state changes."""
        # 1. Occupancy (Instant reaction to Arrival)
        occupancy_sensor = self._get_conf(CONF_OCCUPANCY)
        if occupancy_sensor:
            self.entry.async_on_unload(
                async_track_state_change_event(
                    self.hass, [occupancy_sensor], self._handle_occupancy_change
                )
            )

        # 1b. Fork Phase 4: hallway-motion sensors feed bedtime/wake
        # learning. Optional — without them the learner keeps the prior.
        motion_sensors = self._get_conf(CONF_MOTION_SENSORS) or []
        if motion_sensors:
            self.entry.async_on_unload(
                async_track_state_change_event(
                    self.hass, list(motion_sensors), self._handle_motion_change
                )
            )

        # 1c. Fork Phase 4 (drive update): holistic quiet detection.
        # Any media_player playing anywhere means the house is awake
        # (tracked domain-wide, not a hardcoded list), and hallway
        # lights turning on count as hallway activity alongside motion.
        # Missing entities never break the update cycle: the handlers
        # ignore unknown/unavailable states, and the learner degrades
        # to motion-only when no media/light data exists.
        self.entry.async_on_unload(
            async_track_state_change_event(
                self.hass, ["media_player"], self._handle_media_change
            )
        )
        hallway_lights = self._get_conf(CONF_HALLWAY_LIGHTS) or []
        if hallway_lights:
            self.entry.async_on_unload(
                async_track_state_change_event(
                    self.hass, list(hallway_lights), self._handle_hallway_light_change
                )
            )
        self._seed_quiet_state()

        # Fork (feedback listener): Ben's Yes/No responses to the
        # learned-schedule notifications. The notification automations
        # fire `preheat_feedback` with {type: 'home'|'bedtime'|'away',
        # response: 'yes'|'no'}; _handle_feedback validates the event
        # and adjusts the learner. Malformed events are ignored and
        # the handler never raises, so feedback can never break the
        # update cycle or the event bus.
        self.entry.async_on_unload(
            self.hass.bus.async_listen(EVENT_PREHEAT_FEEDBACK, self._handle_feedback)
        )

        # 2. Climate & Temperature (Reactive Setpoints / Frost Protection - Action 3.3)
        # We want to react immediately if the user changes the setpoint manually on the TRV
        # or if the room temperature drops (Frost Protection).
        # Otherwise, with Adaptive Polling (5 min), we might be too slow.
        reactive_entities = []
        
        climate_entity = self._get_conf(CONF_CLIMATE)
        if climate_entity: reactive_entities.append(climate_entity)
        
        temp_entity = self._get_conf(CONF_TEMPERATURE)
        if temp_entity: reactive_entities.append(temp_entity)
        
        if reactive_entities:
            self.entry.async_on_unload(
                async_track_state_change_event(
                    self.hass, reactive_entities, self._handle_reactive_change
                )
            )

    @callback
    def _handle_reactive_change(self, event) -> None:
        """Handle change in climate or temp sensor (Reactive Mode)."""
        # We don't need complex logic, just trigger an update check.
        # The Debouncer in _async_update_data handles rate limiting if needed,
        # but here we want to ensure we catch the edge.
        self.hass.async_create_task(self.async_request_refresh())

    @callback
    def _handle_motion_change(self, event) -> None:
        """Feed hallway-motion events into sleep/wake learning (Phase 4)."""
        new_state = event.data.get("new_state")
        old_state = event.data.get("old_state")
        if not new_state or not old_state:
            return
        if new_state.state == STATE_ON and old_state.state != STATE_ON:
            self.schedule_learner.record_motion(dt_util.as_local(dt_util.now()))

    @callback
    def _handle_media_change(self, event) -> None:
        """Feed any media_player state change into the quiet detector.

        Domain-wide (not a hardcoded list): any media playing anywhere
        means the house is awake, which blocks a bedtime call.
        Unavailable/unknown states are ignored (they say nothing about
        whether media is playing).
        """
        new_state = event.data.get("new_state")
        if not new_state:
            return
        if new_state.state in ("unavailable", "unknown"):
            return
        self.schedule_learner.record_media(
            dt_util.as_local(dt_util.now()), new_state.state == "playing"
        )

    @callback
    def _handle_hallway_light_change(self, event) -> None:
        """Feed hallway-light-on events into the quiet detector (activity)."""
        new_state = event.data.get("new_state")
        old_state = event.data.get("old_state")
        if not new_state or not old_state:
            return
        if new_state.state == STATE_ON and old_state.state != STATE_ON:
            self.schedule_learner.record_light(dt_util.as_local(dt_util.now()))

    def _seed_quiet_state(self) -> None:
        """Seed the quiet detector with current media/light states.

        Listeners only fire on changes; without seeding, a TV already
        playing (or a light already on) at startup would be invisible
        until it next changed state. Missing entities are ignored.
        """
        now = dt_util.as_local(dt_util.now())
        try:
            for entity_id in self.hass.states.async_entity_ids("media_player"):
                state = self.hass.states.get(entity_id)
                if state is not None and state.state not in ("unavailable", "unknown"):
                    self.schedule_learner.record_media(now, state.state == "playing")
        except Exception as err:  # never break setup on a seeding failure
            _LOGGER.debug("Quiet seeding (media) skipped: %s", err)
        try:
            for entity_id in self._get_conf(CONF_HALLWAY_LIGHTS) or []:
                state = self.hass.states.get(entity_id)
                if state is not None and state.state == STATE_ON:
                    self.schedule_learner.record_light(now)
        except Exception as err:
            _LOGGER.debug("Quiet seeding (lights) skipped: %s", err)

    # Plain method (not @callback): the test harness stubs
    # homeassistant.core.callback with a MagicMock, which would
    # replace a decorated handler and make it untestable. A plain
    # sync method is called identically by hass.bus.async_listen.
    def _handle_feedback(self, event) -> None:
        """Ben's Yes/No response to a learned-schedule notification.

        The notification automations fire ``preheat_feedback`` with
        data ``{type: 'home'|'bedtime'|'away', response: 'yes'|'no'}``.
        A 'yes' confirms the system's call (the observation stands);
        a 'no' means the call was wrong and the learner must not
        reinforce it:
          * bedtime 'no' — discard that date's bedtime observation
            (the quiet detector may have called it too early).
          * home 'no' — the occupancy call was wrong; add one
            correction observation for the current slot, with the
            true state being the opposite of the system's call.
          * away 'no' — the away period was a false alarm; mark it
            rejected so it is never treated as a learning episode
            (occupancy ticks are never fed while away mode is on).
        Unknown or malformed events are ignored. Never raises.
        """
        try:
            data = getattr(event, "data", None)
            if not isinstance(data, dict):
                _LOGGER.debug("preheat_feedback: ignoring event without data")
                return
            fb_type = data.get("type")
            response = data.get("response")
            if not isinstance(fb_type, str) or not isinstance(response, str):
                _LOGGER.debug("preheat_feedback: ignoring malformed event: %r", data)
                return
            fb_type = fb_type.strip().lower()
            response = response.strip().lower()
            if fb_type not in FEEDBACK_TYPES or response not in FEEDBACK_RESPONSES:
                _LOGGER.debug(
                    "preheat_feedback: ignoring unknown type/response: %r", data
                )
                return
            confirmed = response == "yes"
            now = dt_util.as_local(dt_util.now())
            changed = False
            if fb_type == "bedtime":
                changed = self.schedule_learner.apply_bedtime_feedback(now, confirmed)
            elif fb_type == "home":
                changed = self.schedule_learner.apply_occupancy_feedback(now, confirmed)
            elif fb_type == "away":
                if not confirmed:
                    self._away_rejected = True
                    changed = True
            self._record_feedback(fb_type, response, changed, now)
            _LOGGER.info(
                "preheat_feedback: %s=%s (learner changed: %s)",
                fb_type,
                response,
                changed,
            )
            self.hass.async_create_task(self._async_save_data())
        except Exception as err:  # never break the bus on a feedback error
            _LOGGER.warning("preheat_feedback: handler failed: %s", err)

    def _record_occupancy_tick(self, now: datetime, is_occupied: bool) -> None:
        """One occupancy observation per cycle for the schedule learner.

        Away periods are exceptions, not routine: while away mode is
        on, no ticks are fed, so a multi-day trip never teaches the
        routine learner that the house is empty — and a rejected
        (false-alarm) away period can never become a learning episode
        at all.
        """
        if self.away_mode:
            return
        self.schedule_learner.record_tick(now, is_occupied)

    def _record_feedback(
        self, fb_type: str, response: str, changed: bool, now: datetime | None
    ) -> None:
        """Append one feedback event to the bounded, persisted log."""
        try:
            at_iso = now.isoformat() if isinstance(now, datetime) else str(now)
        except Exception:
            at_iso = "unknown"
        self._feedback_log.append(
            {"type": fb_type, "response": response, "changed": bool(changed), "at": at_iso}
        )
        if len(self._feedback_log) > FEEDBACK_LOG_MAX:
            self._feedback_log = self._feedback_log[-FEEDBACK_LOG_MAX:]

    def _handle_occupancy_change(self, event) -> None:
        new_state = event.data.get("new_state")
        old_state = event.data.get("old_state")
        if not new_state or not old_state: return
        
        now = dt_util.utcnow()
        
        if old_state.state != STATE_ON and new_state.state == STATE_ON:
            # ARRIVAL (ON)
            is_new_session = self.session_manager.update(True, now)
            if is_new_session:
                 # Feed planner (Learns this as a Start Time)
                 self.hass.async_create_task(self._learn_arrival_event())
        
        if old_state.state == STATE_ON and new_state.state != STATE_ON:
            # DEPARTURE (OFF)
            self.session_manager.update(False, now)

    async def _learn_arrival_event(self) -> None:
        now = dt_util.now()
        
        # Filter availability to the configured arrival window.
        # Storage constraints and clustering are handled by the Planner.
        win_start_str = self._get_conf(CONF_ARRIVAL_WINDOW_START, DEFAULT_ARRIVAL_WINDOW_START)
        win_end_str = self._get_conf(CONF_ARRIVAL_WINDOW_END, DEFAULT_ARRIVAL_WINDOW_END)
        win_start = self._parse_time_to_minutes(win_start_str, DEFAULT_ARRIVAL_WINDOW_START)
        win_end = self._parse_time_to_minutes(win_end_str, DEFAULT_ARRIVAL_WINDOW_END)
        
        current_minutes = now.hour * 60 + now.minute
        if win_start <= current_minutes <= win_end:
            _LOGGER.debug("Recording arrival at %s", now)
            self.planner.record_arrival(now)
            await self._async_save_data()
            if self.house_collector:
                await self.house_collector.async_record_zone_arrival(self.entry.entry_id, now)

    async def _check_entity_availability(self, entity_id: str, issue_id: str) -> None:
        if not entity_id: return
        state = self.hass.states.get(entity_id)
        if state is None or state.state == "unavailable":
            async_create_issue(
                self.hass, DOMAIN, f"missing_{issue_id}_{self.entry.entry_id}",
                is_fixable=False, severity=IssueSeverity.WARNING,
                translation_key="missing_entity",
                translation_placeholders={"entity": entity_id, "name": self.device_name},
            )
        else:
            async_delete_issue(self.hass, DOMAIN, f"missing_{issue_id}_{self.entry.entry_id}")

    async def _get_operative_temperature(self) -> float:
        # Fork (v2.13.0-fork.1): every reading is converted to °C at
        # ingestion. Upstream used the raw number as °C, so a 71°F room
        # was treated as 71°C. Range checks run AFTER conversion.
        # 1. Primary: Dedicated Sensor (if configured)
        temp_sensor = self._get_conf(CONF_TEMPERATURE)
        if temp_sensor:
            state = self.hass.states.get(temp_sensor)
            if state and state.state not in ("unknown", "unavailable"):
                try:
                    raw = float(state.state)
                    unit = detect_sensor_unit(
                        state.attributes, raw, self._ha_temperature_unit()
                    )
                    celsius = to_celsius(raw, unit)
                    if -40 < celsius < 80:
                        bias = self._get_conf(CONF_AIR_TO_OPER_BIAS, 0.0)
                        return celsius - float(bias)
                except (ValueError, TypeError):
                    pass

        # 2. Secondary: Climate Entity current_temperature
        climate = self._get_conf(CONF_CLIMATE)
        if climate:
             state = self.hass.states.get(climate)
             if state and state.attributes.get("current_temperature") is not None:
                 try:
                     raw = float(state.attributes["current_temperature"])
                     unit = detect_climate_unit(
                         state.attributes, self._ha_temperature_unit()
                     )
                     celsius = to_celsius(raw, unit)
                     if -40 < celsius < 80:
                         # Climate entities typically report Air Temperature.
                         # No additional bias is applied for now, assuming sensor calibration.
                         return celsius
                 except (ValueError, TypeError):
                     pass

        return INVALID_TEMP

    async def _get_target_setpoint(self) -> float:
        # Determine Target Temperature Hierarchy:
        # 1. Climate Entity Current Setpoint (if valid and >= comfort min)
        # 2. Last Learned Comfort Setpoint (from previous sessions)
        # 3. Configured Fallback Temperature
        
        # Check Climate
        climate = self._get_conf(CONF_CLIMATE)
        climate_temp = None
        climate_state = None
        if climate:
             climate_state = self.hass.states.get(climate)
             state = climate_state
             if state and state.attributes.get("temperature"):
                 try:
                     # Fork (v2.13.0-fork.1): convert to °C at ingestion.
                     # Upstream used the raw number as °C, so a 71°F
                     # setpoint was treated as 71°C.
                     raw = float(state.attributes["temperature"])
                     unit = detect_climate_unit(
                         state.attributes, self._ha_temperature_unit()
                     )
                     climate_temp = to_celsius(raw, unit)
                 except ValueError: pass

        # Fork (v2.13.0-fork.1): migrate a comfort setpoint persisted in °F
        # by the unit-blind upstream before it is used or compared below.
        self._migrate_stored_setpoint(climate_state)

        comfort_min = self._get_conf(CONF_COMFORT_MIN, DEFAULT_COMFORT_MIN)
        
        if climate_temp and climate_temp > comfort_min:
             # v2.9.2: Learned Comfort Persistence
             # If room is Occupied (and temp is valid comfort), save it.
             if self.session_manager.is_occupied:
                 if self._last_comfort_setpoint != climate_temp:
                      self._last_comfort_setpoint = climate_temp
                      # Ideally trigger save on change, but lazy save is fine or triggered elsewhere.
                      # We won't force save here to avoid I/O spam on every adjustment, 
                      # rely on next major event or periodic save. 
                      # Actually, to be safe across restarts, let's allow the next save cycle to pick it up.
                 return climate_temp
            
             # If Unoccupied (Eco Mode?), allow using the stored Comfort Setpoint if it's higher.
             # This prevents the "Predicted Duration" from dropping to 0 when the thermostat setback kicks in.
             if self._last_comfort_setpoint is not None:
                 return max(climate_temp, self._last_comfort_setpoint)
                 
             return climate_temp

        if self._last_comfort_setpoint is not None:
             return self._last_comfort_setpoint
             
        fallback = self._get_conf(CONF_COMFORT_FALLBACK, DEFAULT_COMFORT_FALLBACK)
        return fallback

    def _track_temperature_gradient(self, current_temp: float, now: datetime) -> None:
        """Track gradient and detect open windows."""
        if self._prev_temp is None or self._prev_temp_time is None:
            self._prev_temp = current_temp
            self._prev_temp_time = now
            return

        dt = (now - self._prev_temp_time).total_seconds() / 60.0
        if dt < WINDOW_OPEN_TIME: return # Need at least X mins roughly, or keep accumulating? 
        # Update every 5 mins approx if loop is 1 min?
        
        delta = current_temp - self._prev_temp
        
        # Check Gradient
        # Heuristic: Drop > 0.5K in 5 mins
        newly_detected = False
        if delta < WINDOW_OPEN_GRADIENT: # Slightly sensitive
             _LOGGER.info("[%s] Window Open Detected! Gradient: %.2fK in %.1f min", self.device_name, delta, dt)
             self._window_open_detected = True
             self._window_cooldown_counter = WINDOW_COOLDOWN_MIN # Paused for 30 mins
             newly_detected = True
        
        # Reset if counter active
        if self._window_open_detected and not newly_detected:
            self._window_cooldown_counter -= int(dt)
            if self._window_cooldown_counter <= 0:
                _LOGGER.info("Window Open Cooldown finished. Resuming.")
                self._window_open_detected = False
        
        # Reset tracker
        self._prev_temp = current_temp
        self._prev_temp_time = now

    async def _get_blocked_dates_from_calendar(self, start_date: datetime) -> set[date]:
        """Fetch future holidays from calendar."""
        cal_entity = self._get_conf(CONF_CALENDAR_ENTITY)
        if not cal_entity: return set()
        
        try:
            # Cache Check
            now = dt_util.utcnow()
            last_upd = self._calendar_cache["last_update"]
            
            # If cache valid (< 15 min), return it
            if (now - last_upd) < timedelta(minutes=15):
                return self._calendar_cache["blocked_dates"]

            # Lookahead 8 days (cover +7 days fully)
            start_local = start_date # Assuming start_date matches entity timezone logic
            end_local = start_local + timedelta(days=8)
            
            # Service Call with Response
            response = await self.hass.services.async_call(
                "calendar", "get_events",
                {
                    "entity_id": cal_entity, 
                    "start_date_time": start_local.isoformat(), 
                    "end_date_time": end_local.isoformat()
                },
                blocking=True,
                return_response=True
            )
            
            blocked = set()
            if response and cal_entity in response:
                events = response[cal_entity].get("events", [])
                for event in events:
                    # Assume ANY event in this specific calendar denotes a blocking condition (Holiday/Off)
                    start = event.get("start", {})
                    
                    # 1. All Day Event (Simple Date)
                    if "date" in start:
                        try:
                            d = datetime.strptime(start["date"], "%Y-%m-%d").date()
                            blocked.add(d)
                        except ValueError: pass
                    # 2. DateTime Event (Check overlap? For now simpler is better)
                    elif "dateTime" in start:
                        try:
                             dt_start = datetime.fromisoformat(start["dateTime"])
                             blocked.add(dt_start.date())
                        except ValueError: pass
                        
            # Update Cache
            self._calendar_cache["last_update"] = now
            self._calendar_cache["blocked_dates"] = blocked
            
            return blocked
            
        except Exception as e:
            _LOGGER.debug("Calendar query failed: %s", e)
            return set()

    def _get_effective_workday_sensor(self) -> str | None:
        """Get configured sensor or auto-discover default."""
        configured = self._get_conf(CONF_WORKDAY)
        if configured:
            return configured
        
        # Auto-Discovery
        default_entity = "binary_sensor.workday_sensor"
        if self.hass.states.get(default_entity):
            return default_entity
        return None

    # --------------------------------------------------------------------------
    # Resilience & Error Handling
    # --------------------------------------------------------------------------
    def _build_error_state(self, reason: str) -> PreheatData:
        """Return safe fallback state."""
        _LOGGER.error("Update Cycle Error [%s]: %s", self.device_name, reason)
        return PreheatData(False, None, None, 20.0, None, self._last_predicted_duration, 0, 0, False)

    def _handle_update_error(self, err: Exception) -> PreheatData:
        """Handle exceptions."""
        _LOGGER.exception("Unexpected error in update: %s", err)
        return self._build_error_state(str(err))

    def _get_valve_position_with_fallback(self, fallback_mode: str = "active") -> float | None:
        """Get valve position with context-aware fallback."""
        pos = self._get_valve_position()
        if pos is not None: return pos
        if fallback_mode == "active" and self._preheat_active: return 100.0
        elif fallback_mode == "none": return None
        return 0.0

    # --------------------------------------------------------------------------
    # Refactored Main Loop & Helpers
    # --------------------------------------------------------------------------

    async def _async_update_data(self) -> PreheatData:
        """Main Loop (Refactored)."""
        try:

            ctx: Context = await self._collect_context()
            if not ctx["is_sensor_ready"]:
                 self._consecutive_readiness_errors += 1
                 is_no_temp = (self._consecutive_readiness_errors >= NO_TEMP_ERROR_THRESHOLD)
                 if is_no_temp:
                     self.optimal_stop_manager._reason = OS_REASON_NO_TEMPERATURE
                     self.diagnostics._create_issue("no_temperature")
                 
                 now_ts = dt_util.utcnow()
                 is_grace = (now_ts - self._startup_time).total_seconds() < STARTUP_GRACE_SEC
                 
                 msg = f"Update Cycle Error [{self.device_name}]: Sensor Timeout / Unavailable"
                 if is_grace or self._consecutive_readiness_errors < NO_TEMP_ERROR_THRESHOLD:
                      _LOGGER.debug(msg)
                 else:
                      _LOGGER.warning(msg)
                 return PreheatData(
                     preheat_active=False,
                     next_start_time=None,
                     operative_temp=None,
                     target_setpoint=20.0,
                     next_arrival=None,
                     predicted_duration=self._last_predicted_duration,
                     mass_factor=0.0,
                     loss_factor=0.0,
                     learning_active=False,
                     stop_reason=OS_REASON_NO_TEMPERATURE if is_no_temp else None,
                     coast_tau=self.cooling_analyzer.learned_tau,
                     tau_confidence=self.cooling_analyzer.confidence
                 )

            self._consecutive_readiness_errors = 0
            self.diagnostics._delete_issue("no_temperature")
            prediction: Prediction = await self._run_physics_simulation(ctx)
            decision: Decision = self._evaluate_start_decision(ctx, prediction)
            await self._execute_control_actions(ctx, decision)
            await self._post_update_tasks(ctx, decision, prediction)
            if self.house_collector:
                self.house_collector.async_update_listeners()
            return self._build_preheat_data(ctx, prediction, decision)
        except Exception as err:
            return self._handle_update_error(err)

    async def _collect_context(self) -> Context:
        """Collect all necessary state for this cycle."""
        now = dt_util.now()
        op_temp = await self._get_operative_temperature()
        valve_pos = self._get_valve_position_with_fallback("active")
        
        await self.session_manager.check_debounce(dt_util.utcnow())
        
        if op_temp > INVALID_TEMP:
             # Window Detection (Re-enabled)
             self._track_temperature_gradient(op_temp, now)

             v_for_buffer = valve_pos if valve_pos is not None else 0.0
             self.history_buffer.append(HistoryPoint(
                 now.timestamp(), op_temp, v_for_buffer, self._preheat_active
             ))

        # Occupancy
        occ_sensor = self._get_conf(CONF_OCCUPANCY)
        is_occupied = False
        if occ_sensor and self.hass.states.is_state(occ_sensor, STATE_ON):
            is_occupied = True

        # Fork Phase 4: one occupancy observation per cycle for the
        # schedule learner, and refresh the explicit thermal model.
        self._record_occupancy_tick(now, is_occupied)
        self._sync_thermal_learner()
            
        # Window (Attribute based or internal status)
        is_window = self._window_open_detected

        # Calendar / Workday / Next Event
        blocked_dates = await self._get_blocked_dates_from_calendar(now)
        search_start_date = now
        allowed_weekdays = self._get_allowed_weekdays()
        
        if allowed_weekdays is not None:
             ws_conf = self._get_effective_workday_sensor()
             if ws_conf:
                 ws_state = self.hass.states.get(ws_conf)
                 if ws_state and ws_state.state == "off":
                    # Move to tomorrow, but RESET to 00:00:00 to catch morning events
                    next_day = now + timedelta(days=1)
                    search_start_date = datetime.combine(next_day.date(), datetime.min.time(), tzinfo=now.tzinfo)

        zone_next_event = self.planner.get_next_scheduled_event(search_start_date, allowed_weekdays=allowed_weekdays, blocked_dates=blocked_dates)

        # Explicit schedule helper (OFF -> next_event is the next comfort start) is the user's
        # authoritative plan and takes priority over House/learned predictions, except on days
        # excluded by the holiday calendar / workday settings.
        schedule_next_start = self.schedule_provider.get_next_start(now)
        if schedule_next_start is not None and self._is_excluded_day(
            schedule_next_start, now, blocked_dates, allowed_weekdays, search_start_date
        ):
            _LOGGER.debug("[%s] Schedule start %s is on an excluded day, ignoring it", self.device_name, schedule_next_start)
            schedule_next_start = None
        
        house_next_event = None
        house_conf = 0.0
        house_source = "none"
        if self.house_collector:
            house_next_event, house_conf, house_source = self.house_collector.get_next_arrival(now)

        has_confident_house = (house_next_event is not None and house_conf >= 0.7)
        has_house_fallback = house_next_event is not None and house_source in (
            "fallback",
            "learned_fallback",
        )

        # Fork (v2.14.2, passive thermal learning): when the house
        # collector has no usable prediction, fall back to the Phase 4
        # learned schedule's next arrival. The collector is starved
        # (no confident prediction, no fallback window), while the
        # learner already predicts the return — without this the
        # preheat decision has no next event at all and never
        # schedules. Enters the existing confident/fallback
        # arbitration branches unchanged (see
        # _learned_house_prediction for the source strings).
        if not has_confident_house and not has_house_fallback:
            learned_event, learned_conf, learned_source = self._learned_house_prediction(
                now, is_occupied
            )
            if learned_event is not None:
                house_next_event, house_conf, house_source = (
                    learned_event,
                    learned_conf,
                    learned_source,
                )
                has_confident_house = learned_conf >= 0.7
                has_house_fallback = learned_source == "learned_fallback"
        
        if schedule_next_start is not None:
            next_event = schedule_next_start
            next_event_source = "schedule"
        elif has_confident_house or has_house_fallback:
            next_event = house_next_event
            next_event_source = "house"
        else:
            next_event = zone_next_event
            next_event_source = "zone" if zone_next_event is not None else "none"

        # Fork (v2.14.5): if a temporary block suppressed this arrival
        # and the prediction has since rolled past it, retain the event
        # briefly. Without this, clearing the block at/after the
        # predicted arrival leaves no next event and no late start.
        if next_event is None:
            retained = self._retained_blocked_event(now, is_occupied)
            if retained is not None:
                next_event = retained
                next_event_source = "house"
                house_next_event = retained
                house_conf = max(house_conf, 0.7)
                house_source = "learned_fallback"
                has_house_fallback = True

        outdoor_temp = await self._get_outdoor_temp_current()
        self._update_outdoor_availability_issue(now)
        target_setpoint = await self._get_target_setpoint()
        is_ready = (op_temp > INVALID_TEMP)
        
        hvac_action = None
        hvac_mode = None
        climate_ent = self._get_conf(CONF_CLIMATE)
        if climate_ent:
            st = self.hass.states.get(climate_ent)
            if st:
                hvac_mode = st.state
                hvac_action = st.attributes.get("hvac_action")

        forecasts = None
        if self.weather_service:
            forecasts = await self.weather_service.get_forecasts()

        return {
            "now": now, "operative_temp": op_temp, "outdoor_temp": outdoor_temp,
            "valve_position": valve_pos, "is_occupied": is_occupied, "is_window_open": is_window,
            "target_setpoint": target_setpoint, "next_event": next_event, "blocked_dates": blocked_dates,
            "is_sensor_ready": is_ready, "forecasts": forecasts, "preheat_active": self._preheat_active,
            "has_confident_house": has_confident_house, "house_confidence": house_conf,
            "house_next_event": house_next_event, "zone_next_event": zone_next_event,
            "has_house_fallback": has_house_fallback,
            "house_source": house_source,
            "hvac_action": hvac_action, "hvac_mode": hvac_mode,
            "schedule_next_start": schedule_next_start, "next_event_source": next_event_source,
        }

    def _learned_house_prediction(
        self, now: datetime, is_occupied: bool
    ) -> tuple[datetime | None, float, str]:
        """Next arrival from the Phase 4 learned schedule.

        Returns (event, confidence, source) or (None, 0.0, "none").
        Source is "learned" when the prediction confidence clears the
        house threshold (0.7) and "learned_fallback" below it, so the
        existing confident/fallback arbitration branches apply
        unchanged. Only arrivals count: a predicted departure is not
        an event to preheat for, and when the house is occupied there
        is no arrival to preheat for. Away mode is excluded: the
        return warm-up is driven by the separate away signal, and the
        routine learner is not fed while away.
        """
        if is_occupied or self.away_mode:
            return None, 0.0, "none"
        try:
            nxt, kind, conf = self.schedule_learner.predict_next_transition(now)
        except (AttributeError, TypeError, ValueError):
            return None, 0.0, "none"
        if nxt is None or kind != "arrival" or nxt <= now:
            return None, 0.0, "none"
        conf = float(conf) if isinstance(conf, (int, float)) else 0.0
        # Confidence 0 means the learner has finalized no day yet:
        # the prediction is the fixed-schedule prior alone, and the
        # prior must never drive preheat (it would otherwise hijack
        # next_event on day one, before any routine exists).
        if conf <= 0.0:
            return None, 0.0, "none"
        source = "learned" if conf >= 0.7 else "learned_fallback"
        return nxt, conf, source

    @staticmethod
    def _is_excluded_day(
        event: datetime, now: datetime, blocked_dates: set[date],
        allowed_weekdays: list[int] | None, search_start_date: datetime,
    ) -> bool:
        """True if the event falls on a day the user excluded from preheating."""
        day = event.date()
        if day in blocked_dates:
            return True
        if allowed_weekdays is not None and event.weekday() not in allowed_weekdays:
            return True
        # Workday sensor reports today as non-workday (holiday) -> search started tomorrow
        if day < search_start_date.date():
            return True
        return False

    async def _run_physics_simulation(self, ctx: Context) -> Prediction:
        """Run thermal physics simulation."""
        if self._last_comfort_setpoint is None: self._last_comfort_setpoint = ctx["target_setpoint"]
        
        # Define early for closure access
        delta_in = ctx["target_setpoint"] - ctx["operative_temp"]
        
        outdoor_effective = ctx["outdoor_temp"] if ctx["outdoor_temp"] is not None else 10.0
        weather_avail = False
        duration_source = "physics"  # Fork Phase 4; the static branch may switch it.

        # Forecast Integration (Restored Iterative Logic v3)
        if ctx["forecasts"] and self.weather_service:
            weather_avail = True
            
            # Helper for Root Finding: func(d) = calculated_duration(d) - d
            # We want func(d) <= 0.
            def _eval_duration(guess_minutes: float) -> float:
                hours = guess_minutes / 60.0
                t_out = self.physics.calculate_effective_outdoor_temp(ctx["forecasts"], hours)
                
                delta_out_g = ctx["target_setpoint"] - t_out
                calc_dur = self.physics.calculate_duration(delta_in, delta_out_g)
                return calc_dur - guess_minutes

            # Use Root Finding Algorithm
            # Horizon: max_preheat_hours (default 3h = 180m) + buffer
            max_h = self._get_conf(CONF_MAX_PREHEAT_HOURS, DEFAULT_MAX_HOURS)
            uncapped_duration = root_find_duration(_eval_duration, int(max_h * 60) + 60)
            
            # Recalculate finals for trace
            predicted_duration = uncapped_duration # It IS the converged duration
            outdoor_effective = self.physics.calculate_effective_outdoor_temp(ctx["forecasts"], uncapped_duration / 60.0)
            delta_out = ctx["target_setpoint"] - outdoor_effective

            # Fork Phase 7: same confident-learner override as the
            # static branch. Without it the learner can never move
            # preheat timing on the forecast path — the path the
            # daily-arrival decision actually runs.
            thermal_duration = self.thermal_learner.predict_duration_min(
                delta_in, outdoor_effective
            )
            if thermal_duration is not None and uncapped_duration > 0:
                if abs(thermal_duration - uncapped_duration) / uncapped_duration <= 0.5:
                    predicted_duration = thermal_duration
                    uncapped_duration = predicted_duration
                    duration_source = "thermal_learner"
                else:
                    _LOGGER.warning(
                        "[%s] Thermal-learner duration %.0f min disagrees with "
                        "physics %.0f min (>50%%); using physics",
                        self.device_name, thermal_duration, uncapped_duration,
                    )

        else:
             # Standard Static Calc
             # delta_in calculated above
             delta_out = ctx["target_setpoint"] - outdoor_effective
             physics_duration = self.physics.calculate_duration(
                 delta_in, delta_out
             )
             # Fork Phase 4: once the explicit thermal model is confident,
             # its fitted heating rate drives the start time. Guard: if it
             # disagrees with the physics model by >50%, trust physics and
             # log the disagreement (a bad regression must not move heat).
             duration_source = "physics"
             predicted_duration = physics_duration
             thermal_duration = self.thermal_learner.predict_duration_min(
                 delta_in, outdoor_effective
             )
             if thermal_duration is not None and physics_duration > 0:
                 if abs(thermal_duration - physics_duration) / physics_duration <= 0.5:
                     predicted_duration = thermal_duration
                     duration_source = "thermal_learner"
                 else:
                     _LOGGER.warning(
                         "[%s] Thermal-learner duration %.0f min disagrees with "
                         "physics %.0f min (>50%%); using physics",
                         self.device_name, thermal_duration, physics_duration,
                     )
             uncapped_duration = predicted_duration

        # Limit Check (v3 Fix)
        max_preheat = self._get_conf(CONF_MAX_PREHEAT_HOURS, DEFAULT_MAX_HOURS) * 60.0
        capped_duration = min(predicted_duration, max_preheat)
        
        self._last_predicted_duration = capped_duration

        # Comfort buffer: reach the target this many minutes before the arrival.
        # No buffer if no heating is needed at all; total lead is capped by max_preheat_hours.
        buffer_min = self._get_buffer_minutes()
        lead_time = min(capped_duration + buffer_min, max_preheat) if capped_duration > 0 else 0.0
        
        return {
            "predicted_duration": capped_duration, 
            "uncapped_duration": uncapped_duration,
            "buffer_min": buffer_min,
            "lead_time": lead_time,
            "delta_in": delta_in, "delta_out": delta_out, 
            "prognosis": "ok", "weather_available": weather_avail,
            "limit_exceeded": (uncapped_duration > max_preheat),
            "duration_source": duration_source,
        }

    def _update_optimal_stop_and_savings(
        self, ctx: Context, now: datetime, sched_decision: ProviderDecision
    ) -> tuple[bool, datetime | None, str, float, float, float]:
        """Update Optimal Stop Manager and accumulate shadow savings."""
        def forecast_provider(start_dt: datetime, end_dt: datetime) -> float:
            hours = (end_dt - start_dt).total_seconds() / 3600.0
            if ctx["forecasts"] and self.physics:
                try:
                    val = self.physics.calculate_effective_outdoor_temp(ctx["forecasts"], hours)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        return val
                except Exception:
                    pass
            return ctx["outdoor_temp"] if ctx["outdoor_temp"] is not None else 10.0

        profile_key = self._get_conf(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW)
        profile_data = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
        default_coast = profile_data.get("default_coast", 4.0)
        
        tau_hours = max(self.cooling_analyzer.learned_tau, default_coast)
        if self.cooling_analyzer.confidence < GATE_MIN_TAU_CONF:
            tau_hours = 0.0  # Konfidenz-Gate -> kein Coast

        opt_config = {
            CONF_STOP_TOLERANCE: self._get_conf(CONF_STOP_TOLERANCE, 0.5),
            CONF_MAX_COAST_HOURS: self._get_conf(CONF_MAX_COAST_HOURS, 4.0),
            CONF_PHYSICS_MODE: self._get_conf(CONF_PHYSICS_MODE, PHYSICS_STANDARD),
            "forecasts": ctx["forecasts"] or [],
            "system_inertia": self.physics.deadtime,
        }

        # Always call update on optimal_stop_manager
        self.optimal_stop_manager.update(
            current_temp=ctx["operative_temp"],
            target_temp=ctx["target_setpoint"],
            schedule_end=sched_decision.session_end,
            forecast_provider=forecast_provider,
            tau_hours=tau_hours,
            config=opt_config,
            predicted_end=self.planner.get_next_predicted_departure(now)
        )

        is_optimal_stop_active = self.optimal_stop_manager.is_active
        stop_time = self.optimal_stop_manager.stop_time
        stop_reason = self.optimal_stop_manager._reason
        savings_total = self.optimal_stop_manager._savings_total
        savings_remaining = self.optimal_stop_manager._savings_remaining

        # Accumulate Shadow Savings
        if self._last_savings_update is not None:
            elapsed = (now - self._last_savings_update).total_seconds() / 60.0
            if 0 < elapsed < 30:
                if is_optimal_stop_active:
                    self._shadow_metrics["cumulative_shadow_savings"] += elapsed
        self._last_savings_update = now

        return is_optimal_stop_active, stop_time, stop_reason, savings_total, savings_remaining, tau_hours

    def _arbitrate_provider(
        self,
        ctx: Context,
        sched_decision: ProviderDecision,
        learned_decision: ProviderDecision,
        has_confident_house: bool,
        has_house_fallback: bool,
        house_conf: float,
        has_mature_pattern: bool
    ) -> tuple[str, str, ProviderDecision | None, list[str]]:
        """Arbitrate between schedule, house, and learned providers."""
        selected_provider = PROVIDER_NONE
        final_decision = None
        gates_failed = []
        start_source = "none"

        if self.hold_active:
            selected_provider = PROVIDER_MANUAL
            gates_failed.append(GATE_FAIL_MANUAL)
        elif sched_decision.is_valid:
            selected_provider = PROVIDER_SCHEDULE
            final_decision = sched_decision
            start_source = "schedule"
        elif has_confident_house:
            selected_provider = "house"
            final_decision = ProviderDecision(
                should_stop=False,
                session_end=None,
                is_valid=True,
                is_shadow=False,
                confidence=house_conf
            )
            start_source = "house"
        elif has_house_fallback:
            selected_provider = "house"
            final_decision = ProviderDecision(
                should_stop=False,
                session_end=None,
                is_valid=True,
                is_shadow=False,
                confidence=house_conf
            )
            start_source = "house_fallback"
        elif has_mature_pattern and ctx["next_event"] is not None:
            selected_provider = PROVIDER_LEARNED
            final_decision = learned_decision
            start_source = "learned"
        else:
            start_source = "none"
            selected_provider = PROVIDER_NONE
            final_decision = None
            if not sched_decision.is_valid:
                gates_failed.append("schedule_invalid")
            if not learned_decision.is_valid:
                gates_failed.append("learned_invalid")

        return selected_provider, start_source, final_decision, gates_failed

    def _apply_frost_override(self, ctx: Context, now: datetime) -> tuple[bool, bool, datetime | None]:
        """Apply frost protection override if operative temp is below threshold."""
        frost_temp = FROST_PROTECTION_TEMP
        hysteresis = FROST_HYSTERESIS
        frost_override = False
        should_start = False
        start_time = None

        if ctx["operative_temp"] < frost_temp:
            self._frost_active = True
        elif self._frost_active and ctx["operative_temp"] > (frost_temp + hysteresis):
            self._frost_active = False

        if self._frost_active:
            frost_override = True
            should_start = True
            start_time = now

        return frost_override, should_start, start_time

    def _apply_blocks_and_suppression(
        self,
        ctx: Context,
        pred: Prediction,
        now: datetime,
        frost_override: bool,
        final_decision: ProviderDecision | None,
        is_optimal_stop_active: bool,
        should_start: bool,
        start_time: datetime | None
    ) -> tuple[bool, datetime | None, datetime | None, bool, list[str]]:
        """Evaluate blocks (disabled, window open, manual hold) and Optimal Stop suppression."""
        lead = pred.get("lead_time", pred["predicted_duration"])
        potential_demand = False
        if not frost_override and ctx["next_event"] is not None:
            minutes_to_start = (ctx["next_event"] - now).total_seconds() / 60.0
            if minutes_to_start <= lead:
                potential_demand = True

        normal_start_triggered = False
        effective_departure = None
        if not frost_override and final_decision:
            evt = ctx["next_event"]
            dur = lead

            if evt:
                minutes_to_start = (evt - now).total_seconds() / 60.0
                if minutes_to_start <= dur:
                    normal_start_triggered = True

            if final_decision.session_end:
                effective_departure = final_decision.session_end

        blocked = False
        blocked_reasons = []
        if potential_demand:
            if not self.enable_active:
                blocked_reasons.append("disabled")
            if self._window_open_detected:
                blocked_reasons.append("window_open")
            if self.hold_active:
                blocked_reasons.append("manual_hold")
            # Fork Phase 4 (away mode): while the deep setback is active,
            # the normal arrival pre-heat must not fire (the house is
            # empty regardless of routine). During the return warm-up
            # window the block lifts (the separate away_preheat signal
            # drives the warm-up; the normal signal is harmless there).
            if self.away_mode:
                away = self._away_state(
                    now, ctx["target_setpoint"], ctx["outdoor_temp"]
                )
                if away["away_setback_active"]:
                    blocked_reasons.append("away_mode")

            if blocked_reasons:
                blocked = True
                if "window_open" in blocked_reasons and ctx["next_event"]:
                    self._blocked_preheat_event = ctx["next_event"]

        if normal_start_triggered:
            is_optimal_stop_suppressing = is_optimal_stop_active and self._get_conf(CONF_ENABLE_OPTIMAL_STOP, False)
            if (blocked or is_optimal_stop_suppressing) and not frost_override:
                should_start = False
                start_time = None
            else:
                should_start = True
                start_time = now

        return should_start, start_time, effective_departure, blocked, blocked_reasons

    def _build_decision_trace(
        self,
        ctx: Context,
        now: datetime,
        start_source: str,
        selected_provider: str,
        sched_decision: ProviderDecision,
        learned_decision: ProviderDecision,
        has_confident_house: bool,
        house_conf: float,
        house_next_event: datetime | None,
        gates_failed: list[str],
        blocked: bool,
        blocked_reasons: list[str],
        is_optimal_stop_active: bool,
        stop_time: datetime | None,
        savings_total: float,
        savings_remaining: float,
        stop_reason: str,
        tau_hours: float
    ) -> None:
        """Construct the decision trace and update shadow metrics."""
        safety_violations = self._shadow_metrics.get("safety_violations", 0)
        if learned_decision.is_valid and learned_decision.is_shadow and learned_decision.should_stop:
            stop_tolerance = self._get_conf(CONF_STOP_TOLERANCE, 0.5)
            threshold = ctx["target_setpoint"] - stop_tolerance
            if ctx["operative_temp"] < threshold:
                safety_violations = 1
                self._shadow_metrics["safety_violations"] = 1

        shadow_metrics = {
            "safety_violations": safety_violations,
            "cumulative_shadow_savings": self._shadow_metrics.get("cumulative_shadow_savings", 0.0)
        }

        self.decision_trace = {
            KEY_EVALUATED_AT: now.isoformat(),
            "schema_version": SCHEMA_VERSION,
            "start_source": start_source,
            "next_event_source": ctx.get("next_event_source", "none"),
            "next_event": ctx["next_event"].isoformat() if ctx.get("next_event") else None,
            KEY_PROVIDER_SELECTED: selected_provider,
            KEY_PROVIDER_CANDIDATES: {
                PROVIDER_SCHEDULE: asdict(sched_decision),
                PROVIDER_LEARNED: asdict(learned_decision),
                "house": {
                    "is_valid": has_confident_house,
                    "confidence": house_conf,
                    "next_event": house_next_event.isoformat() if house_next_event else None,
                    # Fork (v2.14.2): "learned" / "learned_fallback"
                    # when the event came from the Phase 4 schedule
                    # instead of the house collector.
                    "source": ctx.get("house_source", "none"),
                }
            },
            KEY_GATES_FAILED: gates_failed,
            KEY_PROVIDERS_INVALID: {
                PROVIDER_SCHEDULE: sched_decision.invalid_reason,
                PROVIDER_LEARNED: learned_decision.invalid_reason,
            },
            KEY_GATE_INPUTS: learned_decision.gate_inputs,
            "metrics": shadow_metrics,
            "blocked": blocked,
            "blocked_reasons": blocked_reasons,
            "reason": blocked_reasons[0] if blocked else "none",
            "optimal_stop": {
                "enabled": self._get_conf(CONF_ENABLE_OPTIMAL_STOP, False),
                "active": is_optimal_stop_active and self._get_conf(CONF_ENABLE_OPTIMAL_STOP, False),
                "stop_time": stop_time.isoformat() if stop_time else None,
                "savings_total": savings_total,
                "savings_remaining": savings_remaining,
                "stop_reason": stop_reason,
                "tau_hours": tau_hours,
                "tau_confidence": self.cooling_analyzer.confidence,
                "used_prediction": self.optimal_stop_manager._used_prediction,
            }
        }

    def _evaluate_start_decision(self, ctx: Context, pred: Prediction) -> Decision:
        """Arbitrate between providers and make a decision."""
        now = ctx["now"]

        # 1. Schedule Provider (Pre-evaluation for Optimal Stop session_end)
        provider_ctx = dict(ctx)
        provider_ctx.update({
            "tau_hours": self.cooling_analyzer.learned_tau,
            "physics_deadtime": self.physics.deadtime,
            "potential_savings": 0.0,
            "tau_confidence": 100.0,
            "pattern_confidence": 0.0,
        })
        sched_decision = self.schedule_provider.get_decision(provider_ctx)

        # 2. Update Optimal Stop Manager
        (
            is_optimal_stop_active,
            stop_time,
            stop_reason,
            savings_total,
            savings_remaining,
            tau_hours
        ) = self._update_optimal_stop_and_savings(ctx, now, sched_decision)

        # 3. Update Provider Context with real calculated savings/confidence
        provider_ctx.update({
            "potential_savings": savings_total,
            "tau_confidence": self.cooling_analyzer.confidence,
            "pattern_confidence": getattr(self.planner.last_pattern_result, "confidence", 0.0) if getattr(self.planner, "last_pattern_result", None) else 0.0,
        })
        if sched_decision.session_end:
            provider_ctx["scheduled_end"] = sched_decision.session_end

        learned_decision = self.learned_provider.get_decision(provider_ctx)

        has_mature_pattern = False
        if self.planner.last_pattern_result is not None:
            conf = getattr(self.planner.last_pattern_result, "confidence", 0.0)
            if isinstance(conf, (int, float)):
                has_mature_pattern = conf >= GATE_MIN_PATTERN_CONF

        has_confident_house = ctx.get("has_confident_house", False)
        has_house_fallback = ctx.get("has_house_fallback", False)
        house_conf = ctx.get("house_confidence", 0.0)
        house_next_event = ctx.get("house_next_event")

        # 4. Arbitrate Provider
        (
            selected_provider,
            start_source,
            final_decision,
            gates_failed
        ) = self._arbitrate_provider(
            ctx,
            sched_decision,
            learned_decision,
            has_confident_house,
            has_house_fallback,
            house_conf,
            has_mature_pattern
        )

        # 5. Apply Frost Override
        frost_override, should_start, start_time = self._apply_frost_override(ctx, now)

        # 6. Apply Blocks and Suppression
        (
            should_start,
            start_time,
            effective_departure,
            blocked,
            blocked_reasons
        ) = self._apply_blocks_and_suppression(
            ctx,
            pred,
            now,
            frost_override,
            final_decision,
            is_optimal_stop_active,
            should_start,
            start_time
        )

        # 6b. Planned start (exposed as next_start_time): arrival - (duration + buffer)
        lead = pred.get("lead_time", pred["predicted_duration"])
        evt = ctx["next_event"]
        planned_start = None
        if frost_override:
            planned_start = now
        elif final_decision and evt is not None and lead > 0 and self.enable_active and not self.hold_active:
            planned = evt - timedelta(minutes=lead)
            # Start time reached but suppressed (window open / optimal stop) -> no planned start
            if planned > now or should_start:
                planned_start = planned

        # 7. Build Decision Trace
        self._build_decision_trace(
            ctx,
            now,
            start_source,
            selected_provider,
            sched_decision,
            learned_decision,
            has_confident_house,
            house_conf,
            house_next_event,
            gates_failed,
            blocked,
            blocked_reasons,
            is_optimal_stop_active,
            stop_time,
            savings_total,
            savings_remaining,
            stop_reason,
            tau_hours
        )

        return {
            "should_start": should_start,
            "start_time": start_time,
            "reason": blocked_reasons[0] if blocked else "arbitrated",
            "blocked_by": blocked_reasons,
            "frost_override": frost_override,
            "effective_departure": effective_departure,
            "start_source": start_source,
            "planned_start": planned_start,
        }

    async def _execute_control_actions(self, ctx: Context, dec: Decision) -> None:
        """Execute the decision."""
        self._track_target_reached(ctx["operative_temp"], ctx["target_setpoint"])
        if dec["should_start"]:
             if dec["frost_override"]: _LOGGER.info("Frost Protection Active")
             self._blocked_preheat_event = None
             await self._start_preheat(ctx["operative_temp"])
        else:
             # If currently active, we might need to stop
             if self._preheat_active and not self.hold_active:
                  t = ctx["target_setpoint"]
                  o = ctx["outdoor_temp"] if ctx["outdoor_temp"] is not None else 10.0
                  await self._stop_preheat(ctx["operative_temp"], t, o)

    def _track_target_reached(self, operative_temp: float, target: float) -> None:
        """Remember when the running preheat first reached the target (for learning)."""
        if not self._preheat_active or self._target_reached_at is not None:
            return
        if operative_temp >= target - TARGET_REACHED_TOLERANCE:
            self._target_reached_at = dt_util.utcnow()
            self._target_reached_temp = operative_temp
            _LOGGER.debug("[%s] Preheat target reached at %.1f", self.device_name, operative_temp)

    # -- Fork Phase 4: away mode -----------------------------------------

    def _away_setpoint_c(self, comfort_c: float) -> float:
        """Deep-setback target (°C) while away: Comfort minus the offset.

        Clamped to the away floor (61°F, the blueprint safety floor) so
        the house never drops into a freeze risk.
        """
        try:
            offset_f = float(
                self._get_conf(CONF_AWAY_OFFSET_F, DEFAULT_AWAY_OFFSET_F)
                or DEFAULT_AWAY_OFFSET_F
            )
        except (TypeError, ValueError):
            offset_f = DEFAULT_AWAY_OFFSET_F
        away_c = comfort_c - fahrenheit_delta_to_celsius(offset_f)
        return max(away_c, fahrenheit_to_celsius(AWAY_SETPOINT_FLOOR_F))

    def _away_heat_duration_min(
        self, delta_c: float, outdoor_c: float, comfort_c: float
    ) -> float:
        """Minutes to warm from the away setpoint back to Comfort.

        Same model as the arrival pre-heat: the fitted thermal-learner
        rate once confident (>= 5 episodes), with the >50% disagreement
        guard falling back to the physics model.
        """
        if delta_c <= 0:
            return 0.0
        physics_duration = self.physics.calculate_duration(
            delta_c, max(0.0, comfort_c - outdoor_c)
        )
        thermal_duration = self.thermal_learner.predict_duration_min(
            delta_c, outdoor_c
        )
        if thermal_duration is not None and physics_duration > 0:
            if abs(thermal_duration - physics_duration) / physics_duration <= 0.5:
                return thermal_duration
            _LOGGER.warning(
                "[%s] Away return: thermal-learner duration %.0f min disagrees "
                "with physics %.0f min by >50%%; using physics",
                self.device_name,
                thermal_duration,
                physics_duration,
            )
        return physics_duration

    def _away_return_preheat_start(
        self, now: datetime, comfort_c: float, outdoor_c: float
    ) -> datetime | None:
        """When return pre-heat should start (None if no return set / past)."""
        if not self.away_mode or self.away_return_dt is None:
            return None
        ret = self.away_return_dt
        if ret <= now:
            return None
        delta_c = comfort_c - self._away_setpoint_c(comfort_c)
        duration = self._away_heat_duration_min(delta_c, outdoor_c, comfort_c)
        return ret - timedelta(minutes=duration + self._get_buffer_minutes())

    def _away_state(
        self, now: datetime, comfort_c: float | None, outdoor_c: float | None
    ) -> dict:
        """Away-mode state for the snapshot and the start decision.

        away_setback_active: deep-setback phase (away on, return window
        not reached). away_preheat: return warm-up window (away on, a
        return time is set, and now is within [return_start, return)).
        While away is on, the learned drive signals are forced off (away
        wins over the routine) until away mode is switched off.
        """
        defaults = {
            "away_mode": self.away_mode,
            "away_setback_active": False,
            "away_preheat": False,
            "away_setpoint": None,
            "away_return_dt": self.away_return_dt,
            "away_return_preheat_start": None,
        }
        if not self.away_mode or comfort_c is None:
            return defaults
        outdoor = outdoor_c if outdoor_c is not None else 10.0
        setpoint_c = self._away_setpoint_c(comfort_c)
        start = self._away_return_preheat_start(now, comfort_c, outdoor)
        in_return_window = (
            start is not None
            and self.away_return_dt is not None
            and start <= now < self.away_return_dt
        )
        return {
            **defaults,
            "away_setback_active": not in_return_window,
            "away_preheat": in_return_window,
            "away_setpoint": round(setpoint_c, 2),
            "away_return_preheat_start": start,
        }

    def _quiet_minutes(self) -> int:
        """Configured sustained-quiet window for a bedtime (minutes)."""
        try:
            value = int(
                self._get_conf(CONF_QUIET_MINUTES, DEFAULT_QUIET_MINUTES)
                or DEFAULT_QUIET_MINUTES
            )
        except (TypeError, ValueError):
            value = DEFAULT_QUIET_MINUTES
        return max(5, min(120, value))

    def _sync_quiet_minutes(self) -> None:
        """Apply the configured quiet window to the learner's detector.

        The stored value is from the previous config; the current
        option wins so an options change takes effect after a reload.
        """
        self.schedule_learner.quiet_detector.quiet_minutes = self._quiet_minutes()

    def _phase4_snapshot(self, ctx: Context, pred: Prediction) -> dict:
        """Learned-schedule + thermal-model + away-mode values for PreheatData.

        DRIVE mode (Ben, Nov 10): the learned-occupancy / sleeping /
        wake-window values are the blueprint's schedule inputs. Away mode
        overrides them while active (away wins over the routine). Any
        failure (e.g. the mocked clock in tests) falls back to
        prior/None values instead of breaking the update cycle.
        """
        defaults = {
            "learned_occupancy_prob": 0.0,
            "learned_next_arrival": None,
            "learned_next_departure": None,
            "learned_wake_time": None,
            "learned_bedtime_time": None,
            "learned_schedule_confidence": 0.0,
            "learned_schedule_suggestion": None,
            "learned_sleeping": False,
            "learned_wake_window": False,
            "learned_drive_mode": True,
            "heating_rate_f_per_h": None,
            "cooling_rate_f_per_h": None,
            "heat_loss_min_per_f": None,
            "thermal_duration_source": pred.get("duration_source", "physics"),
            "thermal_episodes": 0,
            "away_mode": self.away_mode,
            "away_setback_active": False,
            "away_preheat": False,
            "away_setpoint": None,
            "away_return_dt": self.away_return_dt,
            "away_return_preheat_start": None,
        }
        try:
            now = ctx["now"]
            learner = self.schedule_learner
            dtype = day_type_for(now.date())
            next_transition, transition_kind, _ = learner.predict_next_transition(now)
            wake_min, _, _ = learner.learned_wake(dtype)
            bedtime_min, _, _ = learner.learned_bedtime(dtype)
            outdoor = ctx["outdoor_temp"] if ctx["outdoor_temp"] is not None else 10.0
            drive_mode = bool(self._get_conf(CONF_DRIVE_MODE, DEFAULT_DRIVE_MODE))
            away = self._away_state(
                now, ctx.get("target_setpoint"), ctx.get("outdoor_temp")
            )
            # Away wins: while the deep setback is active, the learned
            # drive signals are forced off (the house is empty regardless
            # of routine). The suggestion itself is still reported.
            occupancy_prob = round(learner.predict_occupancy(now), 2)
            sleeping = learner.is_sleeping(now)
            # Live wake-up (fork, Nov 14 2026): sustained morning
            # activity ends the sleep window early. The clock alone
            # kept the house "asleep" long after Ben was up — Nov 14:
            # hallway motion 07:54-08:09, learned wake 09:04, sleeping
            # stuck on until the clock said so. A brief night burst
            # never sustains, so a water trip cannot wake the house.
            if sleeping and learner.is_awake(now):
                sleeping = False
            wake_window = learner.in_wake_window(now)
            if away["away_setback_active"]:
                occupancy_prob = 0.0
                sleeping = False
                wake_window = False
                next_transition = None
                transition_kind = None
            return {
                **defaults,
                "learned_occupancy_prob": occupancy_prob,
                "learned_next_arrival": next_transition
                if transition_kind == "arrival"
                else None,
                "learned_next_departure": next_transition
                if transition_kind == "departure"
                else None,
                "learned_wake_time": _next_time_of_day(now, wake_min)
                if wake_min is not None
                else None,
                "learned_bedtime_time": _next_time_of_day(now, bedtime_min)
                if bedtime_min is not None
                else None,
                "learned_schedule_confidence": round(learner.confidence, 2),
                "learned_schedule_suggestion": learner.suggested_schedule(dtype),
                "learned_sleeping": sleeping,
                "learned_wake_window": wake_window,
                "learned_drive_mode": drive_mode,
                "heating_rate_f_per_h": self.thermal_learner.heating_rate_f_per_h(outdoor),
                "cooling_rate_f_per_h": self.thermal_learner.cooling_rate_f_per_h(),
                "heat_loss_min_per_f": round(
                    self.thermal_learner.heat_loss_min_per_f(), 2
                ),
                "thermal_episodes": self.thermal_learner.episode_count,
                **away,
            }
        except (AttributeError, TypeError, ValueError) as err:
            _LOGGER.debug("Phase 4 snapshot fell back to defaults: %s", err)
            return defaults

    def _build_preheat_data(self, ctx: Context, pred: Prediction, dec: Decision) -> PreheatData:
        p_res = getattr(self.planner, 'last_pattern_result', None)

        # Fork Phase 4: learned schedule + explicit thermal model (report only).
        phase4 = self._phase4_snapshot(ctx, pred)

        return PreheatData(
            preheat_active=self._preheat_active,
            next_start_time=dec.get("planned_start"),
            operative_temp=ctx["operative_temp"],
            target_setpoint=ctx["target_setpoint"],
            next_arrival=ctx["next_event"],
            predicted_duration=pred["predicted_duration"],
            mass_factor=self.physics.mass_factor,
            loss_factor=self.physics.loss_factor,
            learning_active=True,
            decision_trace=self.decision_trace,
            window_open=ctx["is_window_open"],
            outdoor_temp=ctx["outdoor_temp"],
            valve_signal=ctx["valve_position"],
            last_comfort_setpoint=self._last_comfort_setpoint,
            deadtime=self.physics.deadtime,
            lead_time=pred.get("lead_time", pred["predicted_duration"]),
            
            # Review Fixes v2
            schedule_summary=self.planner.get_schedule_summary(),
            departure_summary=self.planner.get_departure_schedule_summary(),
            next_departure=dec["effective_departure"],
            hvac_action=ctx["hvac_action"],
            hvac_mode=ctx["hvac_mode"],
            optimal_stop_active=self.optimal_stop_manager.is_active and self._get_conf(CONF_ENABLE_OPTIMAL_STOP, False),
            optimal_stop_time=self.optimal_stop_manager.stop_time,
            stop_reason=self.optimal_stop_manager._reason,
            savings_total=self.optimal_stop_manager._savings_total,
            savings_remaining=self.optimal_stop_manager._savings_remaining,
            coast_tau=self.cooling_analyzer.learned_tau,
            tau_confidence=self.cooling_analyzer.confidence,
            pattern_type=p_res.pattern_type if p_res else None,
            pattern_confidence=p_res.confidence if p_res else 0.0,
            pattern_stability=p_res.stability if p_res else 0.0,
            detected_modes=p_res.modes_found if p_res else None,
            fallback_used=p_res.fallback_used if p_res else False,
            start_source=dec.get("start_source", "none"),
            # Fork Phase 4: learned schedule + explicit thermal model (DRIVE mode)
            # + away mode. The learned signals drive the blueprint.
            **phase4,
        )
    


    def _get_allowed_weekdays(self) -> list[int] | None:
         if self._get_conf(CONF_ONLY_ON_WORKDAYS, False):
             workday_sensor = self._get_effective_workday_sensor()
             if workday_sensor:
                 state = self.hass.states.get(workday_sensor)
                 if state and state.state != "unavailable":
                     w_attr = state.attributes.get("workdays")
                     if isinstance(w_attr, list):
                         week_map = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
                         return [week_map[str(d).lower()] for d in w_attr if str(d).lower() in week_map]
         return None


    async def _start_preheat(self, operative_temp: float) -> None:
        """Start a preheat run. Called every cycle while starting is requested: only the
        first call opens the run, otherwise start time/temperature would be reset each cycle
        and the run could never be learned from."""
        if self._preheat_active:
            return
        self._preheat_active = True
        self._preheat_started_at = dt_util.utcnow()
        self._start_temp = operative_temp
        self._target_reached_at = None
        self._target_reached_temp = None
        self.hass.bus.async_fire(f"{DOMAIN}_started", {"name": self.device_name})
        _LOGGER.info("Preheat STARTED. Temp: %.1f", operative_temp)

    def _extrapolate_missed_run(self, run_minutes: float, achieved: float, required: float) -> tuple[float, float]:
        """Return (duration, rise) to learn from a run that ended below the target.

        Learning "run_minutes for the achieved rise" only confirms the too-short
        prediction that caused the miss. Instead, extrapolate linearly (after the
        deadtime) how long the full rise to the target would have taken.
        """
        if required <= achieved or achieved < MIN_EXTRAPOLATION_RISE:
            return run_minutes, achieved
        rise = min(required, achieved * MAX_EXTRAPOLATION_FACTOR)
        dead = min(self.physics.deadtime, run_minutes)
        duration = dead + (run_minutes - dead) * rise / achieved
        _LOGGER.info(
            "[%s] Target missed by %.1f K: learning extrapolated %.0f min for %.1f K (run %.0f min, achieved %.1f K)",
            self.device_name, required - achieved, duration, rise, run_minutes, achieved,
        )
        return duration, rise

    def _end_run(self) -> None:
        """Clear run state and notify."""
        self._preheat_active = False
        self._preheat_started_at = None
        self._start_temp = None
        self._target_reached_at = None
        self._target_reached_temp = None
        self.hass.bus.async_fire(f"{DOMAIN}_stopped", {"name": self.device_name})

    async def _stop_preheat(self, end_temp: float, target: float, outdoor: float, aborted: bool = False) -> None:
        if not self._preheat_active: return
        
        if self._consecutive_readiness_errors >= NO_TEMP_ERROR_THRESHOLD:
            _LOGGER.warning("Skipping model/deadtime learning in _stop_preheat: zone has no temperature")
            self._end_run()
            return
        
        now = dt_util.utcnow()
        if not aborted and self._start_temp is not None and self._preheat_started_at is not None:
            # LEARN
            
            # Don't learn if Window Open detected recently
            if self._window_open_detected:
                _LOGGER.info("Skipping learning due to Open Window detected.")
            else:
                self.diagnostics.data["last_learning_attempt_ts"] = now.timestamp()
                await self._async_save_data()

                # Learn the heat-up time: from start until the target was reached.
                # The rest of the run (holding the target until arrival, incl. the comfort
                # buffer) is not heat-up time.
                if self._target_reached_at is not None:
                    learn_end = self._target_reached_at
                    delta_in = self._target_reached_temp - self._start_temp
                    duration = max(0.0, (learn_end - self._preheat_started_at).total_seconds() / 60)
                else:
                    learn_end = now
                    duration, delta_in = self._extrapolate_missed_run(
                        max(0.0, (now - self._preheat_started_at).total_seconds() / 60),
                        end_temp - self._start_temp,
                        target - self._start_temp,
                    )
                delta_out = target - outdoor # Approx average delta
                
                # Valve Sensor Check (Average over the heat-up period)
                start_ts = self._preheat_started_at.timestamp()
                end_ts = learn_end.timestamp()
                
                # Try average first
                valve_pos_avg = self.history_buffer.get_average_valve(start_ts, end_ts)
                
                # Fallback to current if buffer empty (unlikely)
                if valve_pos_avg is None:
                     valve_pos_avg = self._get_valve_position_with_fallback("passive")
                
                _LOGGER.debug("Learning Check: Valve Avg=%.1f (over %.1f min, target reached: %s)",
                              valve_pos_avg if valve_pos_avg else 0, duration,
                              self._target_reached_at is not None)
                
                # V3: Analyze Deadtime
                new_deadtime = self.deadtime_analyzer.analyze(self.history_buffer.get_all())
                if new_deadtime:
                     self.physics.update_deadtime(new_deadtime)
                     _LOGGER.info("Deadtime Updated: %.1f min", self.physics.deadtime)
                
                success = self.physics.update_model(
                    duration, delta_in, delta_out, valve_pos_avg,
                    outdoor_valid=self._outdoor_is_real,
                )
                if success:
                    self.diagnostics.note_model_update(self.physics)
                    await self._async_save_data()
                    _LOGGER.info("Learning Success: Mass=%.1f, Loss=%.1f", self.physics.mass_factor, self.physics.loss_factor)

                # Fork Phase 4: the same warm-up episode feeds the explicit
                # thermal model (all °C internally; °F only at exposure).
                if self.thermal_learner.record_episode(
                    duration, delta_in, outdoor, self.physics.deadtime
                ):
                    await self._async_save_data()
        
        self._end_run()

    async def _get_outdoor_temp_current(self) -> float:
        # Caching logic
        now = dt_util.utcnow()
        if self._last_weather_check and (now - self._last_weather_check).total_seconds() < 900:
            return self._cached_outdoor_temp

        # 1. Dedicated outdoor sensor takes precedence
        #    (local microclimate beats the coarse regional forecast spot value)
        #    Fork (v2.13.0-fork.1): convert to °C at ingestion, same unit
        #    bug class as the indoor readings — a °F sensor or an Imperial
        #    weather entity would otherwise feed the thermal model raw °F.
        sensor = self._get_conf(CONF_OUTDOOR_TEMP)
        if sensor:
            state = self.hass.states.get(sensor)
            if state and state.state not in ("unavailable", "unknown"):
                try:
                    raw = float(state.state)
                    unit = detect_outdoor_unit(
                        state.attributes, self._ha_temperature_unit()
                    )
                    self._cached_outdoor_temp = to_celsius(raw, unit)
                    self._last_weather_check = now
                    self._outdoor_is_real = True
                    self._last_real_outdoor_ts = now
                    return self._cached_outdoor_temp
                except (ValueError, TypeError):
                    pass

        # 2. Weather entity attribute (current value).
        #    Forecast look-ahead is handled separately by WeatherService and is unaffected.
        weather = self._get_conf(CONF_WEATHER_ENTITY)
        if weather:
            state = self.hass.states.get(weather)
            if state:
                temp = state.attributes.get("temperature")
                if temp is not None:
                    try:
                        unit = detect_outdoor_unit(
                            state.attributes, self._ha_temperature_unit()
                        )
                        self._cached_outdoor_temp = to_celsius(float(temp), unit)
                        self._last_weather_check = now
                        self._outdoor_is_real = True
                        self._last_real_outdoor_ts = now
                        return self._cached_outdoor_temp
                    except (ValueError, TypeError):
                        pass

        # 3. No valid source -> degraded fallback. NOT a real reading: must not feed learning.
        #    (No cache write -> we keep retrying every cycle until a source recovers.)
        self._outdoor_is_real = False
        return 10.0

    OUTDOOR_UNAVAILABLE_SECONDS = 1800  # 30 min

    def _update_outdoor_availability_issue(self, now: datetime) -> None:
        # If nothing is configured at all, the config-time 'no_outdoor_source' issue covers it.
        if not (self._get_conf(CONF_OUTDOOR_TEMP) or self._get_conf(CONF_WEATHER_ENTITY)):
            return
        if self._outdoor_is_real:
            self.diagnostics._delete_issue("outdoor_source_unavailable")
            return
        last = self._last_real_outdoor_ts
        if last is None or (now - last).total_seconds() >= self.OUTDOOR_UNAVAILABLE_SECONDS:
            self.diagnostics._create_issue("outdoor_source_unavailable")

    async def _update_comfort_learning(self, current_setpoint: float, is_occupied: bool) -> None:
        if self._consecutive_readiness_errors >= NO_TEMP_ERROR_THRESHOLD:
            return
        if not is_occupied or not self.session_manager.is_occupied:
            return
        
        if not self.session_manager.session_start_time:
            return
            
        duration = (dt_util.utcnow() - self.session_manager.session_start_time).total_seconds() / 60
        if duration < 15: return
        
        if self._last_comfort_setpoint != current_setpoint:
            self._last_comfort_setpoint = current_setpoint
            await self._async_save_data()

    async def force_preheat_on(self) -> None:
        """Manually start preheat."""
        op_temp = await self._get_operative_temperature()
        await self._start_preheat(op_temp)
        self.async_update_listeners()

    async def stop_preheat_manual(self) -> None:
        """Manually stop preheat."""
        op_temp = await self._get_operative_temperature()
        target = await self._get_target_setpoint()
        outdoor = await self._get_outdoor_temp_current()
        # User request: Try to learn even if stopped manually, if data is valid.
        # Physics module filters out noise (small deltas).
        await self._stop_preheat(op_temp, target, outdoor, aborted=False)
        self.async_update_listeners()

    async def reset_gain(self) -> None:
        """Reset thermal model (Legacy Name)."""
        await self.reset_model()

    async def reset_model(self) -> None:
        """Reset thermal model parameters to profile defaults."""
        profile_key = self._get_conf(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW)
        profile_data = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
        self.physics.reset(profile_data)
        await self._async_save_data()
        _LOGGER.info(
            "[%s] Physics Model RESET to '%s' defaults (mass=%.1f, loss=%.1f, deadtime=%.1f).",
            self.device_name, profile_key,
            self.physics.mass_factor, self.physics.loss_factor, self.physics.deadtime,
        )
        # Recompute so entities show the reset values (re-publishing self.data would show stale ones)
        await self.async_refresh()

    async def recompute(self) -> None:
        """Force immediate recomputation."""
        _LOGGER.debug("Forced Recompute requested.")
        await self.async_refresh()

    async def reset_arrivals(self) -> None:
        """Reset learned schedule history."""
        self.planner = PreheatPlanner() # Empty history
        await self._async_save_data()
        _LOGGER.info("Arrival History RESET.")
        self.async_update_listeners()

    def _get_valve_position(self) -> float | None:
        """Get current valve position from sensor or climate attribute."""
        # 1. Dedicated Sensor
        valve_entity = self._get_conf(CONF_VALVE_POSITION)
        if valve_entity:
            st = self.hass.states.get(valve_entity)
            if st and st.state not in ("unknown", "unavailable"):
                try: return float(st.state)
                except ValueError: pass
        
        # 2. Climate Attribute (KNX 'command_value', or generic 'valve_position')
        climate_entity = self._get_conf(CONF_CLIMATE)
        if climate_entity:
            st = self.hass.states.get(climate_entity)
            if st:
                # Common attribute names
                for attr in ["valve_position", "command_value", "pi_heating_demand", "output_val"]:
                    val = st.attributes.get(attr)
                    if val is not None:
                        try: return float(val)
                        except ValueError: pass
        return None

    # -- Fork (v2.14.2): passive thermal learning ----------------------

    async def _observe_passive_warmup(self, ctx: Context) -> None:
        """Observe blueprint-driven warm-ups and learn from them.

        The thermal model only ever learned from integration-driven
        preheat runs (_stop_preheat), and none ever ran — a bootstrap
        deadlock. The blueprint warms the house every morning
        (Sleep -> Wake / Home) and every afternoon (Leave -> Home);
        those warm-ups are the same physics. This observer watches
        the climate entity each cycle and, when a warm-up ends, feeds
        the SAME calls _stop_preheat makes
        (physics.update_model + thermal_learner.record_episode) and
        persists.

        Data-only: recording an episode changes no control
        behaviour. The fitted rate is only used once the learner is
        confident (>= 5 episodes) and agrees with the physics model
        within 50% (see _run_physics_simulation). Away-mode
        deep-setback recoveries count: the house's heating rate does
        not depend on why the house was cold.
        """
        # Integration-driven runs are learned by _stop_preheat; never
        # double-feed. If one starts mid-session, abandon the passive
        # session — the run's own learning covers it.
        if self._preheat_active:
            self._passive_warmup = None
            return
        # Same guard as _stop_preheat: a window open recently means
        # the warm-up is not a clean heating episode.
        if self._window_open_detected:
            if self._passive_warmup is not None:
                _LOGGER.debug("[%s] Passive warm-up discarded: window open", self.device_name)
                self._passive_warmup = None
            return

        now = ctx["now"]
        op_temp = ctx["operative_temp"]
        target = ctx["target_setpoint"]
        outdoor = ctx["outdoor_temp"] if ctx["outdoor_temp"] is not None else 10.0
        heating = ctx.get("hvac_action") == "heating"
        session = self._passive_warmup

        if session is None:
            if heating and op_temp < target - TARGET_REACHED_TOLERANCE:
                self._passive_warmup = {
                    "start_ts": now.timestamp(),
                    "start_temp_c": op_temp,
                    "target_c": target,
                    "outdoor_sum_c": outdoor,
                    "outdoor_n": 1,
                    "non_heating_since": None,
                }
            return

        # A setpoint move ends the session against the temperature
        # achieved so far; the next cycle opens a fresh session.
        if abs(target - session["target_c"]) > PASSIVE_SETPOINT_CHANGE_K:
            await self._close_passive_warmup(op_temp, now)
            return
        # Target reached (or the setpoint dropped to/below the current
        # temperature): the warm-up is over.
        if target <= op_temp + TARGET_REACHED_TOLERANCE:
            await self._close_passive_warmup(op_temp, now)
            return

        session["outdoor_sum_c"] += outdoor
        session["outdoor_n"] += 1
        if heating:
            session["non_heating_since"] = None
            return
        if session["non_heating_since"] is None:
            session["non_heating_since"] = now
            return
        idle_min = (now - session["non_heating_since"]).total_seconds() / 60.0
        if idle_min >= PASSIVE_NON_HEATING_GRACE_MIN:
            await self._close_passive_warmup(op_temp, now)

    async def _close_passive_warmup(self, end_temp: float, end: datetime) -> None:
        """Feed one completed passive warm-up to the thermal model."""
        session = self._passive_warmup
        self._passive_warmup = None
        if session is None:
            return
        await self._feed_warmup_session(
            start_ts=session["start_ts"],
            start_temp_c=session["start_temp_c"],
            target_c=session["target_c"],
            end_temp_c=end_temp,
            end_ts=end.timestamp(),
            outdoor_avg_c=session["outdoor_sum_c"] / max(1, session["outdoor_n"]),
            outdoor_valid=self._outdoor_is_real,
            analyze_deadtime=True,
            source="Passive",
        )

    async def _feed_warmup_session(
        self,
        *,
        start_ts: float,
        start_temp_c: float,
        target_c: float,
        end_temp_c: float,
        end_ts: float,
        outdoor_avg_c: float,
        outdoor_valid: bool,
        analyze_deadtime: bool = True,
        source: str = "Passive",
        stats: dict[str, int] | None = None,
    ) -> bool:
        """Feed one completed warm-up to the thermal model.

        Shared by the live observer (``_close_passive_warmup``) and the
        one-time history backfill, so both learn from the same data
        through the same guards. Mirrors the learning block of
        ``_stop_preheat``: rise >= MIN_DELTA_K, plausible rate and
        effective duration (enforced inside
        ``ThermalLearner.record_episode``), deadtime analysis, then
        the same ``physics.update_model`` /
        ``thermal_learner.record_episode`` calls and persistence.
        Returns True when the learner recorded the episode. Short
        top-up cycles and sub-degree rises are not episodes.

        ``analyze_deadtime`` is False for backfilled sessions: the
        live history buffer holds no samples from the backfill window,
        so analysing it would be meaningless — backfilled sessions use
        the physics model's current deadtime.

        Fork Phase 8: the deadtime passed to ``record_episode`` is
        the MEASURED deadtime only. ``physics.deadtime`` is a profile
        prior (15 min for Radiators) until the analyzer measures a
        real one, and subtracting the prior rejects every real
        warm-up in this house (5–13 min cycles go to <= 0 effective
        minutes; longer legs inflate past the rate cap). An
        unmeasured deadtime is passed as 0.0, so the effective
        duration is the full duration. The prediction path is
        untouched: ``calculate_duration`` and the learner sync still
        use the profile deadtime as a prior.

        ``stats`` (when given) counts the outcome by reason —
        "recorded", "deadtime", "rate", "other" (rise too small and
        anything else) — for the backfill summary.
        """
        duration = max(0.0, (end_ts - start_ts) / 60.0)
        delta_in = end_temp_c - start_temp_c
        if delta_in < MIN_DELTA_K:
            _LOGGER.debug(
                "[%s] %s warm-up skipped: rise %.2f K too small",
                self.device_name, source, delta_in,
            )
            if stats is not None:
                stats["other"] += 1
            return False
        # Deadtime analysis over the warm-up, as in _stop_preheat.
        if analyze_deadtime:
            new_deadtime = self.deadtime_analyzer.analyze(self.history_buffer.get_all())
            if new_deadtime:
                self.physics.update_deadtime(new_deadtime)
        delta_out = target_c - outdoor_avg_c
        valve_pos_avg = self.history_buffer.get_average_valve(start_ts, end_ts)
        if valve_pos_avg is None:
            valve_pos_avg = self._get_valve_position_with_fallback("passive")
        # Fork Phase 7: a house with no valve source at all must not
        # feed 0.0 — the physics valve guard rejects 0.0, so the model
        # could never learn here. Pass None (the guard in update_model
        # is skipped when valve_position is None) only when there is
        # no valve source; a real valve sensor reading 0% still keeps
        # the guard. Keyed on _get_valve_position(), not the averaged
        # value: the history buffer stores 0.0 for valveless houses,
        # so the average is indistinguishable from a real valve at 0%.
        if self._get_valve_position() is None:
            valve_pos_avg = None
        success = self.physics.update_model(
            duration, delta_in, delta_out, valve_pos_avg,
            outdoor_valid=outdoor_valid,
        )
        # Fork Phase 8: only a measured deadtime is subtracted in the
        # learning guards (see docstring). getattr with a False
        # default keeps the old behaviour for a mocked physics model
        # in tests (its deadtime_measured attribute is a truthy mock).
        deadtime_for_learning = (
            self.physics.deadtime
            if getattr(self.physics, "deadtime_measured", False)
            else 0.0
        )
        recorded = self.thermal_learner.record_episode(
            duration, delta_in, outdoor_avg_c, deadtime_for_learning
        )
        if recorded:
            self._passive_episodes += 1
            if stats is not None:
                stats["recorded"] += 1
        elif stats is not None:
            reason = getattr(self.thermal_learner, "last_reject_reason", None)
            stats["deadtime" if reason == "deadtime" else "rate" if reason == "rate" else "other"] += 1
        if success or recorded:
            self.diagnostics.data["last_learning_attempt_ts"] = dt_util.utcnow().timestamp()
            await self._async_save_data()
            _LOGGER.info(
                "[%s] %s warm-up learned: %.0f min, %.2f K rise, "
                "outdoor %.1f C (episodes=%d)",
                self.device_name, source, duration, delta_in, outdoor_avg_c,
                self.thermal_learner.episode_count,
            )
        return recorded

    async def _fetch_significant_states(self, start, end, entity_ids):
        """History-query seam (mocked in tests).

        Same call as the arrival bootstrap (``scan_history_from_recorder``),
        plus an end time so the backfill never reads past its cutoff.
        """
        from homeassistant.components.recorder import history, get_instance

        return await get_instance(self.hass).async_add_executor_job(
            history.get_significant_states,
            self.hass,
            start,
            end,
            entity_ids,
        )

    def _climate_states_to_samples(self, states) -> list[ClimateSample | None]:
        """Convert recorder climate states to °C samples.

        A state that is unavailable/unknown, or lacks a numeric setpoint
        / current temperature, becomes a None break: a gap must close
        any open session rather than merge two warm-ups across it.
        The unit is detected once, from the first usable state's
        attributes (same helper as the live target-setpoint read).
        """
        samples: list[ClimateSample | None] = []
        unit: str | None = None
        ha_unit = hass_temperature_unit(self.hass)
        for state in states:
            if state.state in ("unavailable", "unknown"):
                samples.append(None)
                continue
            attrs = state.attributes or {}
            if unit is None:
                unit = detect_climate_unit(attrs, ha_unit)
            try:
                setpoint = float(attrs["temperature"])
                current = float(attrs["current_temperature"])
                ts = state.last_changed.timestamp()
            except (KeyError, TypeError, ValueError, AttributeError):
                samples.append(None)
                continue
            samples.append(
                ClimateSample(
                    ts=ts,
                    temp_c=to_celsius(current, unit),
                    target_c=to_celsius(setpoint, unit),
                    heating=attrs.get("hvac_action") == "heating",
                )
            )
        return samples

    def _outdoor_states_to_samples(
        self, states, is_weather: bool
    ) -> list[tuple[float, float]]:
        """Convert outdoor-source states to (timestamp, °C) samples.

        Weather entities carry the reading in the ``temperature``
        attribute; a dedicated sensor carries it in the state itself.
        Unavailable states and unparseable readings are dropped (the
        carry-forward merge simply has fewer points to work with).
        """
        samples: list[tuple[float, float]] = []
        unit: str | None = None
        ha_unit = hass_temperature_unit(self.hass)
        for state in states:
            if state.state in ("unavailable", "unknown"):
                continue
            attrs = state.attributes or {}
            if unit is None:
                unit = detect_outdoor_unit(attrs, ha_unit)
            raw = attrs.get("temperature") if is_weather else state.state
            try:
                value = float(raw)
                ts = state.last_changed.timestamp()
            except (TypeError, ValueError, AttributeError):
                continue
            samples.append((ts, to_celsius(value, unit)))
        return samples

    def _reset_thermal_learning_state(self) -> None:
        """Clean slate for a versioned backfill re-run.

        Restores the physics model to the current profile defaults
        and replaces the learner with a fresh one, so a fixed
        backfill re-learns the same history window instead of
        double-counting the previous version's survivors. The
        prediction prior (profile deadtime) is re-synced into the
        fresh learner; the measured-deadtime flag resets to False
        with the profile defaults (``physics.reset``).
        """
        profile_key = self._get_conf(CONF_HEATING_PROFILE, PROFILE_RADIATOR_NEW)
        profile_data = HEATING_PROFILES.get(profile_key, HEATING_PROFILES[PROFILE_RADIATOR_NEW])
        self.physics.reset(profile_data)
        self.thermal_learner = ThermalLearner()
        self._passive_episodes = 0
        self._sync_thermal_learner()

    async def _backfill_thermal_history(self) -> None:
        """One-time bootstrap: learn the thermal model from recorder history.

        The passive observer only learns from warm-ups that complete
        after the install, so a fresh model sits at zero episodes for
        days. The recorder already holds the last ~10 days of warm-ups
        (morning Sleep -> Wake/Home, afternoon Leave -> Home); this
        reconstructs those sessions with the same rules as the live
        observer and feeds them through the same
        ``_feed_warmup_session`` calls. Data-only: nothing about
        control behaviour changes, and no confidence gate is relaxed —
        the model reports whatever episode count the history supports.

        Versioned once-only: ``backfill_version`` is stamped (and
        saved) BEFORE the work, so one attempt per version is all
        there ever is — no retry loop, and a crash mid-feed can never
        double-count sessions on the next restart. A store whose
        recorded version is older than BACKFILL_VERSION re-runs once
        (the v2.14.3 backfill stored no version, so it reads as 0 and
        the fixed backfill re-runs after the upgrade); on a re-run
        the thermal learning state is reset first, so the same
        window is re-learned from a clean slate instead of
        double-counting the previous version's survivors. The legacy
        ``backfill_done`` flag is what marks a store as a re-run
        (a previous version ran) rather than a first run — a first
        run still skips when the live observer already taught the
        model. The same version never re-runs. Sessions are reconstructed only up to
        the cutoff captured when the backfill was scheduled, so a
        warm-up the live observer is watching can never be fed twice:
        sessions closing after the cutoff belong to the live observer
        alone.
        """
        if self._backfill_version >= BACKFILL_VERSION:
            return
        # Mark the version (and the legacy flag) first (see docstring):
        # one attempt per version, then done.
        stored_version = self._backfill_version
        # The legacy flag is the re-run signal: v2.14.3 stamped it
        # without a version, so a store with backfill_done=True and
        # no version is a previous backfill version that already fed
        # (possibly wrong) episodes. A fresh install has it False.
        stored_done = self._backfill_done
        self._backfill_version = BACKFILL_VERSION
        self._backfill_done = True
        await self._async_save_data()
        try:
            if stored_done:
                # Versioned re-run: a previous backfill version
                # already fed (possibly wrong) episodes into this
                # model. Reset first so the fixed logic re-learns
                # the same window from a clean slate instead of
                # double-counting the survivors. This also wipes
                # any episodes the live observer recorded since the
                # old backfill — a deliberate trade-off (live state
                # is 1 episode / 0 samples, so nothing worth
                # preserving is lost).
                self._reset_thermal_learning_state()
                _LOGGER.info(
                    "[%s] Thermal backfill re-run (v%d -> v%d): "
                    "thermal learning state reset",
                    self.device_name, stored_version, BACKFILL_VERSION,
                )
            elif self.thermal_learner.episode_count > 0 or self.physics.sample_count > 0:
                _LOGGER.info(
                    "[%s] Thermal backfill skipped: model already has %d episode(s)",
                    self.device_name, self.thermal_learner.episode_count,
                )
                return
            climate = self._get_conf(CONF_CLIMATE)
            if not climate:
                _LOGGER.info(
                    "[%s] Thermal backfill skipped: no climate entity configured",
                    self.device_name,
                )
                return
            cutoff = self._backfill_cutoff or dt_util.utcnow()
            start = cutoff - timedelta(days=BACKFILL_DAYS)
            # Outdoor source, same precedence as _get_outdoor_temp_current.
            outdoor_entity = self._get_conf(CONF_OUTDOOR_TEMP)
            outdoor_is_weather = False
            if not outdoor_entity:
                outdoor_entity = self._get_conf(CONF_WEATHER_ENTITY)
                outdoor_is_weather = True
            entity_ids = [climate] + ([outdoor_entity] if outdoor_entity else [])
            history_data = await self._fetch_significant_states(start, cutoff, entity_ids)
            if not history_data:
                _LOGGER.info(
                    "[%s] Thermal backfill: no recorder history available",
                    self.device_name,
                )
                return
            climate_states = history_data.get(climate, []) or []
            if len(climate_states) > BACKFILL_MAX_STATES:
                _LOGGER.warning(
                    "[%s] Thermal backfill: %d climate states, keeping the most recent %d",
                    self.device_name, len(climate_states), BACKFILL_MAX_STATES,
                )
                climate_states = climate_states[-BACKFILL_MAX_STATES:]
            outdoor_samples: list[tuple[float, float]] = []
            if outdoor_entity:
                outdoor_samples = self._outdoor_states_to_samples(
                    history_data.get(outdoor_entity, []) or [], outdoor_is_weather
                )
            samples = attach_outdoor(
                self._climate_states_to_samples(climate_states), outdoor_samples
            )
            sessions = reconstruct_sessions(
                samples,
                non_heating_grace_min=BACKFILL_NON_HEATING_GRACE_MIN,
                setpoint_change_k=PASSIVE_SETPOINT_CHANGE_K,
                target_tolerance_k=TARGET_REACHED_TOLERANCE,
            )
            stats = {"recorded": 0, "deadtime": 0, "rate": 0, "other": 0}
            skipped_no_outdoor = 0
            for session in sessions:
                if not session.outdoor_known:
                    # No real outdoor reading covered this session: the
                    # reconstructed 10.0 C placeholder must never enter
                    # the regression as if it were measured.
                    skipped_no_outdoor += 1
                    continue
                await self._feed_warmup_session(
                    start_ts=session.start_ts,
                    start_temp_c=session.start_temp_c,
                    target_c=session.target_c,
                    end_temp_c=session.end_temp_c,
                    end_ts=session.end_ts,
                    outdoor_avg_c=session.outdoor_avg_c,
                    outdoor_valid=session.outdoor_known,
                    analyze_deadtime=False,
                    source="Backfilled",
                    stats=stats,
                )
            # Fork Phase 8: WARNING, not INFO — this is a one-time
            # bootstrap event, and the HA UI log only surfaces
            # WARNING and above, so the INFO summary was invisible
            # live (a successful v2.14.3 run looked like a silent
            # failure). The rejection breakdown shows which guard
            # ate the sessions that did not become episodes.
            _LOGGER.warning(
                "[%s] Thermal backfill: %d episode(s) from %d warm-up session(s) "
                "(%d skipped: no outdoor coverage; rejected: %d deadtime, %d rate, %d other) "
                "in %d climate states (learner episodes=%d, confident=%s)",
                self.device_name, stats["recorded"], len(sessions), skipped_no_outdoor,
                stats["deadtime"], stats["rate"], stats["other"],
                len(climate_states),
                self.thermal_learner.episode_count, self.thermal_learner.is_confident,
            )
        except Exception:
            _LOGGER.exception(
                "[%s] Thermal history backfill failed", self.device_name
            )

    async def _post_update_tasks(self, ctx: Context, decision: Decision, pred: Prediction) -> None:
        """Run tasks after main update loop (non-critical)."""
        # 1. Update Polling
        self._update_polling_interval(decision.get("planned_start"), ctx["is_occupied"])
        
        # 2. Comfort Learning
        await self._update_comfort_learning(ctx["target_setpoint"], ctx["is_occupied"])
        
        # 3. Diagnostics
        # Grace period check to avoid falses during boot
        current_uptime = (dt_util.utcnow() - self._startup_time).total_seconds()
        if current_uptime >= STARTUP_GRACE_SEC:
             await self.diagnostics.check_all(ctx, self.physics, self.weather_service, pred)

        # 4. Cooling Analyzer Learning (M2)
        if ctx["operative_temp"] > INVALID_TEMP and ctx["outdoor_temp"] is not None and self._outdoor_is_real:
            valve = self._get_valve_position()
            hvac_action = ctx.get("hvac_action")
            
            is_heating = (
                self._preheat_active
                or (valve is not None and valve >= VALVE_HEATING_THRESHOLD)
                or (hvac_action == "heating")
            )
            
            # Ghost-Heating-Guard
            is_ghost_heating = False
            if valve is not None and valve < VALVE_HEATING_THRESHOLD and hvac_action in ("idle", "off"):
                if self._preheat_active:
                    is_ghost_heating = True
                    
            if is_ghost_heating:
                is_heating = False
                valid_cooling = False
            else:
                valid_cooling = (not is_heating) and (not ctx["is_window_open"])
                
            # Feed to analyzer
            # Note: Ghost-Heating-Guard prevents learning boost cycles without physical heat input as cooling
            self.cooling_analyzer.add_data_point(
                dt=ctx["now"],
                t_in=ctx["operative_temp"],
                t_out=ctx["outdoor_temp"],
                is_heating=is_heating,
                window_open=ctx["is_window_open"],
                valid_cooling=valid_cooling
            )
            
            # Periodically analyze (every 60 minutes)
            now = ctx["now"]
            if self._last_cooling_analysis is None:
                self._last_cooling_analysis = now
            elif (now - self._last_cooling_analysis).total_seconds() >= 3600:
                self._last_cooling_analysis = now
                old_tau = self.cooling_analyzer.learned_tau
                old_conf = self.cooling_analyzer.confidence
                
                self.cooling_analyzer.analyze()
                
                if self.cooling_analyzer.learned_tau != old_tau or self.cooling_analyzer.confidence != old_conf:
                    _LOGGER.info("Cooling analyzer learned new parameters: tau=%.2fh, confidence=%.1f%%", 
                                 self.cooling_analyzer.learned_tau, self.cooling_analyzer.confidence * 100)
                    await self._async_save_data()

        # 5. Fork (v2.14.2): passive thermal learning — observe
        # blueprint-driven warm-ups (data-only; see
        # _observe_passive_warmup).
        await self._observe_passive_warmup(ctx)

    def _update_polling_interval(self, next_start: datetime | None, is_occupied: bool) -> None:
        """
        Adjust polling interval based on activity (Adaptive Polling).
        - Active (1 min): Preheat Active, Occupied, Window Open, or approaching Next Start.
        - Idle (5 min): Otherwise.
        """
        # Default: Idle
        new_interval = timedelta(minutes=5)
        
        # 1. Preheat Active (Highest Priority)
        # 2. Occupied (User might change setpoint manually -> fast reaction)
        # 3. Window Open (Fast recovery detection)
        if self._preheat_active or is_occupied or self._window_open_detected:
            new_interval = timedelta(minutes=1)
        
        # 4. Approaching Start (< 2 hours)
        elif next_start:
            # Check time delta
            now = dt_util.utcnow()
            diff = (next_start - now).total_seconds()
            if 0 < diff < 7200: # 2 hours
                 new_interval = timedelta(minutes=1)
                 
        # Update if changed
        if self.update_interval != new_interval:
            _LOGGER.debug("Adaptive Polling: Updating interval to %s (was %s)", new_interval, self.update_interval)
            self.update_interval = new_interval


    @property
    def preheat_active(self) -> bool:
        """Return True if preheat is active."""
        return self._preheat_active

    async def analyze_history(self) -> None:
        """Analyze history and report Data Maturity (Button Action)."""
        _LOGGER.debug("Manual History Analysis Requested")
        await self.scan_history_from_recorder()
        await self._generate_history_report()

    async def _generate_history_report(self) -> None:
        """Generate persistent notification with data stats."""
        
        # 1. Gather Stats from Departure History (Recorder)
        # {weekday: [sessions]}
        weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        report_lines = []
        
        total_sessions = 0
        
        for i, name in enumerate(weekdays):
            sessions = self.planner.history_departure.get(i, [])
            count = len(sessions)
            total_sessions += count
            
            # Detailed breakdown if data exists
            if count > 0:
                # Show last time
                last = sessions[-1]
                mins = last.get("minutes", 0)
                h = mins // 60
                m = mins % 60
                report_lines.append(f"{name}: {count} sessions (Last: {h:02d}:{m:02d})")
            else:
                report_lines.append(f"{name}: 0 sessions")
                
        # 2. Add v2/Legacy Stats if relevant
        v2_count = sum(len(v) for v in self.planner.history_v2.values())
        
        msg = (
            f"Total Recorder Sessions: {total_sessions}\n"
            f"Legacy (v2) Data Points: {v2_count}\n\n"
            "Breakdown by Weekday:\n" + 
            "\n".join(report_lines)
        )
        
        # 3. Create Persistent Notification
        await self.hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "Preheat Data Report",
                "message": msg,
                "notification_id": f"preheat_report_{self.entry.entry_id}"
            }
        )

    async def set_enabled(self, enabled: bool) -> None:
        """Enable/Disable the integration logic."""
        self.enable_active = enabled
        _LOGGER.debug("Master Enabled Changed to: %s", enabled)
        await self._async_save_data() # Persist immediately
        
        # Stop preheating immediately if disabled
        if not enabled and self._preheat_active:
            _LOGGER.info("Integration disabled while active. Stopping preheat immediately.")
            await self.stop_preheat_manual()

        await self.async_refresh()

    async def set_hold(self, hold: bool) -> None:
        """Enable/Disable Hold mode."""
        self.hold_active = hold
        _LOGGER.debug("Hold Active Changed to: %s", hold)
        
        # Stop preheating immediately if Hold enabled
        if hold and self._preheat_active:
            _LOGGER.info("Hold activated while active. Stopping preheat immediately.")
            await self.stop_preheat_manual()

        # Hold state is NOT persisted by design (Vacation mode prevents accidental lock-out on restart)
        # But we trigger an update.
        await self.async_refresh()

    # -- Fork Phase 4: away mode ------------------------------------------

    async def set_away_mode(self, on: bool) -> None:
        """Turn away mode on/off (used by the away switch).

        Away overrides the learned schedule: while on, the blueprint
        holds a deep low-energy setback instead of the routine. Turning
        away off resumes normal learned drive and, if a return pre-heat
        was running, stops it. The return datetime is cleared when away
        is switched off (the trip is over); a stale (past) return is
        cleared when away is switched on.
        """
        self.away_mode = bool(on)
        # A mode change starts a fresh away period: clear any
        # rejection recorded for the previous trip (see _handle_feedback).
        self._away_rejected = False
        now = dt_util.now()
        if on and self.away_return_dt is not None:
            # A stale (past) return is cleared when away is switched on.
            # A timezone-naive value cannot be compared safely; clear it
            # rather than crash on a naive/aware mismatch.
            if self.away_return_dt.tzinfo is None:
                _LOGGER.warning("Away mode: clearing timezone-naive return time")
                self.away_return_dt = None
            elif self.away_return_dt <= now:
                _LOGGER.info("Away mode: clearing stale return time %s", self.away_return_dt)
                self.away_return_dt = None
        else:
            self.away_return_dt = None
            # Stop any return pre-heat that was running.
            if self._preheat_active:
                _LOGGER.info("Away mode off; stopping return pre-heat.")
                await self.stop_preheat_manual()
        await self._async_save_data()
        await self.async_refresh()

    async def set_away_return(self, value: datetime | None) -> None:
        """Set (or clear) the away return date/time.

        The value is a local timezone-aware datetime; None clears it.
        The fork then computes a return pre-heat start so the house
        reaches Comfort by the return time. A return in the past is
        ignored (cleared).
        """
        if value is None:
            self.away_return_dt = None
        else:
            value = dt_util.as_local(value)
            if value <= dt_util.now():
                _LOGGER.warning("Away return %s is in the past; ignoring", value)
                self.away_return_dt = None
            else:
                self.away_return_dt = value
        await self._async_save_data()
        await self.async_refresh()