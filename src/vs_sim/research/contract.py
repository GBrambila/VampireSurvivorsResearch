"""Campos e limites compartilhados pelos consumidores do objeto decodificado."""

OBSERVATION_CONTRACT = "069ad104fa5cf391951bfc77d827679ec72ea0aa"
WHIP_TYPE = 3
PASSIVE_TYPES = {"AmountCharm": 55, "ArmorCharm": 57}
ENEMY_TYPES = (0, 1, 2, 3, 6, 7, 8, 13, 16, 18, 53)
HP_EDGES = (0.25, 0.75, 1.25, 2, 5, 10, 25, 100)
ENEMY_STATS = ("hp", "speed_u_s", "closing_u_s", "attack_power_raw", "footprint_u2")
MODIFIER_FIELDS = (
    "might_raw", "area_raw", "amount_raw", "projectile_speed_raw", "duration_raw", "cooldown_raw",
    "move_speed_raw", "armor_raw", "magnet_raw", "growth_raw", "luck_raw", "recovery_raw", "curse_raw",
)
PRIORITY_CAP = 16
PROPERTY_CAP = 512
GEM_NEIGHBORS = 24
REGION_COUNT = 32
DEFENSIVE_OBSERVATION_KIND = "sim_defensive_observation"
DEFENSIVE_OBSERVATION_CONTRACT = "sim_defensive_observation.v1"
OBSTACLE_OBSERVATION_CONTRACT = "sim_defensive_observation.v2"
OBSTACLE_OBSERVATION_SCHEMA_VERSION = 2
