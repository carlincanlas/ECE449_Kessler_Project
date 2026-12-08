# SnoopyFlyingAce - genetic fuzzy tree controller for the Kessler Game (Asteroids)
# Group #13
# Hang, Damien Minh-Lee
# Nguyen, Ricky
# Canlas, Carlin 
#
# A weakness we still notice in our controller is that it struggles when starting with many
# asteroids at spawn, and mine use is not as effective as it could be due to our time constraints. 

# Three fuzzy systems, all controlling the ship every frame:
#   1. Targeting : stable asteroid aim + bullet travel time -> turn_rate, fire
#   2. Movement  : mine/threat/center target + speed + bearing -> signed thrust
#   3. Mines     : approaching asteroid + bearing + speed + thrust -> drop_mine
#
# A genetic algorithm (at the bottom of this file) tunes the genes in GENE_SPEC.

import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from kesslergame import KesslerController, Scenario, KesslerGame, GraphicsType
try:
    from kesslergame import TrainerEnvironment      # fast, no graphics
except ImportError:
    TrainerEnvironment = None

# (name, default, low, high) -- the GA searches between low and high.
GENE_SPEC = [
    ("bullet_s",     0.05,  0.02, 0.15),   # s: bullet travel time that counts as "short"
    ("near_hi",    200.0,  100.0, 400.0),   # px: where "Near" asteroid distance ends
    ("thrust_scale", 6.0,   0.5,   24.0),    # multiplier: fuzzy +/-20 output can map to the game's +/-480 range, change to 6.0 default from 1.0 to increase base thrust
    ("mine_near",   80.0,   40.0, 150.0),   # px: "Near" distance for mine drops
    ("mine_fast",    5.0,    2.0,  20.0),   # m/s: speed transition scale for mine-drop rules
    ("mine_gap_s",   0.0,    0.0,  10.0),   # s: minimum time between mine drops
]

# Trained genes go here (same order as GENE_SPEC)

# DEFAULT_GENES = [g[1] for g in GENE_SPEC]

#DEFAULT_GENES = [0.0312, 137.7451, 2.8111, 89.7316, 5.0561, 0.0034]
#Post-training genes, 12 individuals, 6 generations, 2 training cases
#this one works for the v2 copy
#DEFAULT_GENES = [0.0304, 164.0812, 6.7668, 89.9448, 12.7369, 0.0022]
#after movement changes
#DEFAULT_GENES = [0.0426, 177.7202, 3.3207, 89.4759, 4.6783, 0.0084]
#change movement to 5.
#DEFAULT_GENES = [0.1071, 237.0104, 5.1265, 79.2032, 4.9369, 0.2347]

#DEFAULT_GENES = [0.1071, 237.0104, 6.1265, 79.2032, 4.9369, 0.2347]
#post training
#DEFAULT_GENES = [0.02, 194.0517, 9.8007, 95.8948, 6.2422, 0.0059]
#Current highest performance genes
#DEFAULT_GENES = [0.0488, 115.4308, 10.5635, 63.6482, 5.6221, 0.501]
#current test
#DEFAULT_GENES = [0.0348, 132.7523, 15.2734, 68.6518, 6.8115, 0.1844]

# Best genes found by the genetic algorithm at the bottom of this file
# (population 12, 6 generations, 2 training scenarios).
# To retrain: python snoopy_flying_ace.py 12 6
# Order matches GENE_SPEC above.
#DEFAULT_GENES = [0.0393, 110.6937, 21.4859, 50.5474, 4.4087, 0.2244]
#DEFAULT_GENES = [0.0514, 110.6937, 24.0, 53.3388, 4.4087, 0.2244]
DEFAULT_GENES = [0.0393, 100.0, 22.2373, 50.5474, 3.8093, 0.4191]

BULLET_SPEED = 800.0
THRUST_MAX = 480.0
SHIP_RADIUS = 20.0
MINE_FUSE_SECONDS = 3.0
MINE_BLAST_RADIUS = 150.0
CENTER_ARRIVAL_RADIUS = 50.0
THREAT_HORIZON_SECONDS = 2.0
THREAT_SAFETY_MARGIN = 20.0
TARGET_LOCK_FRAMES = 8
TARGET_SWITCH_MARGIN = 50.0
TARGET_TRACK_TOLERANCE = 75.0


class SnoopyFlyingAce(KesslerController):

    def __init__(self, genes: Optional[Sequence[float]] = None):
        raw = list(genes) if genes is not None else list(DEFAULT_GENES)
        if len(raw) != len(GENE_SPEC):
            raise ValueError(f"expected {len(GENE_SPEC)} genes, got {len(raw)}")
        self.g: Dict[str, float] = {
            name: min(max(float(v), lo), hi)
            for (name, _default, lo, hi), v in zip(GENE_SPEC, raw)
        }
        self._frame = 0
        self._last_mine_frame = -10 ** 9
        self._aim_target_track: Optional[Tuple[float, float, float, float, float]] = None
        self._aim_target_frame = 0
        self._aim_target_lock_until = 0
        self._build_targeting()
        self._build_movement()
        self._build_mines()

    @staticmethod
    def _wrapped_delta(delta: float, period: float) -> float:
        return (delta + period / 2) % period - period / 2

    def _find_approaching_threat(
        self,
        asteroids: Sequence[Dict],
        ship_position: Tuple[float, float],
        ship_velocity: Tuple[float, float],
        map_size: Tuple[float, float],
        ship_radius: float,
    ) -> Optional[Tuple[Dict, float, float, float]]:
        """Return the most urgent asteroid predicted to enter the safety radius."""
        map_width, map_height = map_size
        ship_x, ship_y = ship_position
        ship_vx, ship_vy = ship_velocity
        best_score = float('inf')
        best_threat = None

        for asteroid in asteroids:
            dx = self._wrapped_delta(asteroid["position"][0] - ship_x, map_width)
            dy = self._wrapped_delta(asteroid["position"][1] - ship_y, map_height)
            rvx = asteroid["velocity"][0] - ship_vx
            rvy = asteroid["velocity"][1] - ship_vy
            relative_speed_squared = rvx * rvx + rvy * rvy
            collision_radius = ship_radius + asteroid["radius"] + THREAT_SAFETY_MARGIN
            wrap_x = math.ceil(abs(rvx) * THREAT_HORIZON_SECONDS / map_width) + 1
            wrap_y = math.ceil(abs(rvy) * THREAT_HORIZON_SECONDS / map_height) + 1

            for image_x in range(-wrap_x, wrap_x + 1):
                for image_y in range(-wrap_y, wrap_y + 1):
                    image_dx = dx + image_x * map_width
                    image_dy = dy + image_y * map_height
                    if relative_speed_squared > 1e-12:
                        time_to_closest = max(
                            0.0,
                            -(image_dx * rvx + image_dy * rvy) / relative_speed_squared,
                        )
                    else:
                        time_to_closest = 0.0
                    if time_to_closest > THREAT_HORIZON_SECONDS:
                        continue

                    closest_dx = image_dx + rvx * time_to_closest
                    closest_dy = image_dy + rvy * time_to_closest
                    closest_distance = math.hypot(closest_dx, closest_dy)
                    if closest_distance > collision_radius:
                        continue

                    score = (
                        time_to_closest / THREAT_HORIZON_SECONDS
                        + closest_distance / max(collision_radius, 1e-6)
                    )
                    if score < best_score:
                        best_score = score
                        best_threat = (asteroid, math.hypot(dx, dy), dx, dy)

        return best_threat

    def _select_aim_target(
        self,
        candidates: Sequence[Tuple[Dict, float, float, float]],
        map_size: Tuple[float, float],
        delta_time: float,
    ) -> Optional[Tuple[Dict, float, float, float]]:
        if not candidates:
            self._aim_target_track = None
            return None

        nearest = min(candidates, key=lambda candidate: candidate[1])
        selected = nearest
        if self._aim_target_track is not None:
            old_x, old_y, old_vx, old_vy, old_radius = self._aim_target_track
            elapsed = (self._frame - self._aim_target_frame) * delta_time
            expected_x = (old_x + old_vx * elapsed) % map_size[0]
            expected_y = (old_y + old_vy * elapsed) % map_size[1]
            tracked = min(
                candidates,
                key=lambda candidate: math.hypot(
                    self._wrapped_delta(candidate[0]["position"][0] - expected_x, map_size[0]),
                    self._wrapped_delta(candidate[0]["position"][1] - expected_y, map_size[1]),
                ),
            )
            track_error = math.hypot(
                self._wrapped_delta(tracked[0]["position"][0] - expected_x, map_size[0]),
                self._wrapped_delta(tracked[0]["position"][1] - expected_y, map_size[1]),
            )
            track_tolerance = max(
                TARGET_TRACK_TOLERANCE,
                old_radius + tracked[0]["radius"] + TARGET_SWITCH_MARGIN,
            )
            switch_margin = (
                2 * TARGET_SWITCH_MARGIN
                if self._frame <= self._aim_target_lock_until
                else TARGET_SWITCH_MARGIN
            )
            if track_error <= track_tolerance and tracked[1] <= nearest[1] + switch_margin:
                selected = tracked

        asteroid = selected[0]
        x, y = asteroid["position"]
        vx, vy = asteroid["velocity"]
        self._aim_target_track = (x, y, vx, vy, asteroid["radius"])
        self._aim_target_frame = self._frame
        if selected is nearest:
            self._aim_target_lock_until = self._frame + TARGET_LOCK_FRAMES
        return selected

    def _build_targeting(self):
        s = self.g["bullet_s"]

        bullet_time = ctrl.Antecedent(np.arange(0, 1.0, 0.002), 'bullet_time')
        theta_delta = ctrl.Antecedent(np.arange(-math.pi / 30, math.pi / 30, 0.002), 'theta_delta')
        ship_turn = ctrl.Consequent(np.arange(-180, 180, 1), 'ship_turn')
        ship_fire = ctrl.Consequent(np.arange(-1, 1, 0.1), 'ship_fire')

        bullet_time['S'] = fuzz.trimf(bullet_time.universe, [0, 0, s])
        bullet_time['M'] = fuzz.trimf(bullet_time.universe, [0, s, 2 * s])
        bullet_time['L'] = fuzz.smf(bullet_time.universe, 0.0, 2 * s)

        theta_delta['NL'] = fuzz.zmf(theta_delta.universe, -math.pi / 30, -2 * math.pi / 90)
        theta_delta['NM'] = fuzz.trimf(theta_delta.universe, [-math.pi / 30, -2 * math.pi / 90, -math.pi / 90])
        theta_delta['NS'] = fuzz.trimf(theta_delta.universe, [-2 * math.pi / 90, -math.pi / 90, math.pi / 90])
        theta_delta['PS'] = fuzz.trimf(theta_delta.universe, [-math.pi / 90, math.pi / 90, 2 * math.pi / 90])
        theta_delta['PM'] = fuzz.trimf(theta_delta.universe, [math.pi / 90, 2 * math.pi / 90, math.pi / 30])
        theta_delta['PL'] = fuzz.smf(theta_delta.universe, 2 * math.pi / 90, math.pi / 30)

        ship_turn['NL'] = fuzz.trimf(ship_turn.universe, [-180, -180, -120])
        ship_turn['NM'] = fuzz.trimf(ship_turn.universe, [-180, -120, -60])
        ship_turn['NS'] = fuzz.trimf(ship_turn.universe, [-120, -60, 60])
        ship_turn['PS'] = fuzz.trimf(ship_turn.universe, [-60, 60, 120])
        ship_turn['PM'] = fuzz.trimf(ship_turn.universe, [60, 120, 180])
        ship_turn['PL'] = fuzz.trimf(ship_turn.universe, [120, 180, 180])

        ship_fire['N'] = fuzz.trimf(ship_fire.universe, [-1, -1, 0.0])
        ship_fire['Y'] = fuzz.trimf(ship_fire.universe, [0.0, 1, 1])

        # Same 18 rules as the original: aim at the target; fire when nearly
        # aimed, or at any angle when the bullet travel time is short.
        rules = []
        for bt in ('L', 'M', 'S'):
            for th in ('NL', 'NM', 'NS', 'PS', 'PM', 'PL'):
                fire_label = 'Y' if (bt == 'S' or th in ('NS', 'PS')) else 'N'
                rules.append(ctrl.Rule(bullet_time[bt] & theta_delta[th],
                                       (ship_turn[th], ship_fire[fire_label])))

        self.targeting_control = ctrl.ControlSystem(rules)
        self.targeting_sim = ctrl.ControlSystemSimulation(self.targeting_control)

    def _build_movement(self):
        near_hi = self.g["near_hi"]

        dist = ctrl.Antecedent(np.arange(0, 801, 1), 'asteroid_distance')
        speed = ctrl.Antecedent(np.arange(0, 401, 1), 'ship_speed')
        alignment = ctrl.Antecedent(np.arange(-1.0, 1.01, 0.01), 'target_alignment')
        movement_goal = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'movement_goal')
        thrust = ctrl.Consequent(np.arange(-20, 20.1, 0.1), 'ship_thrust')

        dist['Near'] = fuzz.trimf(dist.universe, [0, 0, near_hi])
        dist['Medium'] = fuzz.trimf(dist.universe, [100, 300, 500])
        dist['Far'] = fuzz.trimf(dist.universe, [350, 800, 800])

        speed['Slow'] = fuzz.trimf(speed.universe, [0, 0, 100])
        speed['Medium'] = fuzz.trimf(speed.universe, [50, 150, 250])
        speed['Fast'] = fuzz.trimf(speed.universe, [200, 400, 400])

        alignment['Behind'] = fuzz.trapmf(alignment.universe, [-1, -1, -0.5, -0.2])
        alignment['Side'] = fuzz.trimf(alignment.universe, [-0.5, 0, 0.5])
        alignment['Ahead'] = fuzz.trapmf(alignment.universe, [0.2, 0.5, 1, 1])

        movement_goal['Avoid'] = fuzz.trimf(movement_goal.universe, [0, 0, 0.5])
        movement_goal['Seek'] = fuzz.trimf(movement_goal.universe, [0.5, 1, 1])

        thrust['ReverseHigh'] = fuzz.trapmf(thrust.universe, [-20, -20, -15, -8])
        thrust['ReverseMedium'] = fuzz.trimf(thrust.universe, [-15, -8, 0])
        thrust['ReverseLow'] = fuzz.trimf(thrust.universe, [-8, -4, 0])
        thrust['Zero'] = fuzz.trimf(thrust.universe, [-5, 0, 5])
        thrust['ForwardLow'] = fuzz.trimf(thrust.universe, [0, 4, 8])
        thrust['ForwardMedium'] = fuzz.trimf(thrust.universe, [0, 8, 15])
        thrust['ForwardHigh'] = fuzz.trapmf(thrust.universe, [8, 15, 20, 20])

        magnitude_rules = [
            ('Near', 'Slow', 'High'),
            ('Near', 'Medium', 'Medium'),
            ('Near', 'Fast', 'Low'),
            ('Medium', 'Slow', 'High'),
            ('Medium', 'Medium', 'Medium'),
            ('Medium', 'Fast', 'Low'),
            ('Far', 'Slow', 'High'),
            ('Far', 'Medium', 'High'),
            ('Far', 'Fast', 'Medium'),
        ]
        rules = []
        for distance, velocity, magnitude in magnitude_rules:
            condition = dist[distance] & speed[velocity]
            for goal, directions in (
                ('Avoid', (('Ahead', 'Reverse'), ('Behind', 'Forward'))),
                ('Seek', (('Ahead', 'Forward'), ('Behind', 'Reverse'))),
            ):
                rules.append(ctrl.Rule(
                    condition & movement_goal[goal] & alignment['Side'],
                    thrust[f'Forward{magnitude}']))
                for direction, sign in directions:
                    rules.append(ctrl.Rule(
                        condition & movement_goal[goal] & alignment[direction],
                        thrust[f'{sign}{magnitude}']))

        self.movement_control = ctrl.ControlSystem(rules)
        self.movement_sim = ctrl.ControlSystemSimulation(self.movement_control)

    def _build_mines(self):
        mn = self.g["mine_near"]
        mf = self.g["mine_fast"]

        mdist = ctrl.Antecedent(np.arange(0, 801, 1), 'mine_distance')
        mspeed = ctrl.Antecedent(np.arange(0, 241, 1), 'mine_speed')
        alignment = ctrl.Antecedent(np.arange(-1.0, 1.01, 0.01), 'asteroid_alignment')
        incoming = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'asteroid_incoming')
        thrust = ctrl.Antecedent(np.arange(-1.0, 1.01, 0.01), 'ship_thrust_fraction')
        mout = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'mine_output')

        mdist['Near'] = fuzz.trimf(mdist.universe, [0, 0, mn])
        mdist['Far'] = fuzz.trimf(mdist.universe, [0.5 * mn, 800, 800])

        mspeed['Slow'] = fuzz.trapmf(mspeed.universe, [0, 0, min(2 * mf, 60), min(8 * mf, 120)])
        mspeed['Medium'] = fuzz.trimf(mspeed.universe, [0.5 * mf, 120, 240])
        mspeed['Fast'] = fuzz.trapmf(mspeed.universe, [100, 160, 240, 240])

        alignment['Behind'] = fuzz.trapmf(alignment.universe, [-1, -1, -0.5, -0.1])
        alignment['Side'] = fuzz.trimf(alignment.universe, [-0.3, 0, 0.3])
        alignment['Ahead'] = fuzz.trapmf(alignment.universe, [0.1, 0.5, 1, 1])

        incoming['No'] = fuzz.trimf(incoming.universe, [0, 0, 0.5])
        incoming['Yes'] = fuzz.trimf(incoming.universe, [0.5, 1, 1])

        thrust['ReverseSlight'] = fuzz.trapmf(thrust.universe, [-0.35, -0.25, -0.05, 0])
        thrust['Coast'] = fuzz.trimf(thrust.universe, [-0.12, 0, 0.12])
        thrust['ForwardLow'] = fuzz.trimf(thrust.universe, [0, 0.15, 0.35])
        thrust['ForwardMedium'] = fuzz.trimf(thrust.universe, [0.2, 0.5, 0.8])
        thrust['ForwardHigh'] = fuzz.trapmf(thrust.universe, [0.65, 0.85, 1, 1])

        mout['No'] = fuzz.trimf(mout.universe, [0, 0, 0.5])
        mout['Yes'] = fuzz.trimf(mout.universe, [0.5, 1, 1])

        rules = [
            ctrl.Rule(incoming['No'], mout['No']),
            ctrl.Rule(alignment['Ahead'], mout['No']),
            ctrl.Rule(mdist['Far'], mout['No']),
            ctrl.Rule(
                mdist['Near'] & incoming['Yes'] & alignment['Behind']
                & mspeed['Fast'] & (thrust['ForwardLow'] | thrust['Coast']),
                mout['Yes']),
            ctrl.Rule(
                mdist['Near'] & incoming['Yes'] & alignment['Behind']
                & mspeed['Medium'] & thrust['ForwardMedium'],
                mout['Yes']),
            ctrl.Rule(
                mdist['Near'] & incoming['Yes'] & alignment['Behind']
                & mspeed['Slow'] & thrust['ForwardHigh'],
                mout['Yes']),
            ctrl.Rule(
                mdist['Near'] & incoming['Yes'] & alignment['Behind']
                & mspeed['Fast'] & thrust['ReverseSlight'],
                mout['Yes']),
            ctrl.Rule(
                mdist['Near'] & incoming['Yes'] & alignment['Side']
                & (mspeed['Medium'] | mspeed['Fast']),
                mout['Yes']),
            ctrl.Rule(
                mdist['Near'] & incoming['Yes'] & alignment['Side']
                & mspeed['Slow'] & thrust['ForwardHigh'],
                mout['Yes']),
        ]
        self.mine_control = ctrl.ControlSystem(rules)
        self.mine_sim = ctrl.ControlSystemSimulation(self.mine_control)

    @staticmethod
    def _run(sim, inputs: Dict[str, float], out: str, default: float) -> float:
        """Run one fuzzy system; fall back to `default` if no rule fires."""
        try:
            for key, value in inputs.items():
                sim.input[key] = float(value)
            sim.compute()
            return float(sim.output[out])
        except Exception:
            return default

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        self._frame += 1
        asteroids = game_state["asteroids"]
        ship_x, ship_y = ship_state["position"][0], ship_state["position"][1]
        map_width, map_height = game_state["map_size"]
        try:
            delta_time = float(game_state["delta_time"])
        except KeyError:
            delta_time = 1 / 30

        nearest = None
        nearest_d = float('inf')
        rel_x = rel_y = 0.0
        asteroid_candidates = []
        for a in asteroids:
            dx = self._wrapped_delta(a["position"][0] - ship_x, map_width)
            dy = self._wrapped_delta(a["position"][1] - ship_y, map_height)
            d = math.hypot(dx, dy)
            asteroid_candidates.append((a, d, dx, dy))
            if d < nearest_d:
                nearest, nearest_d = a, d
                rel_x, rel_y = dx, dy
        aim_target = self._select_aim_target(
            asteroid_candidates,
            (map_width, map_height),
            delta_time,
        )

        heading = math.radians(ship_state["heading"])
        if nearest is not None:
            ax, ay = nearest["position"][0], nearest["position"][1]
            relative_bearing = (math.atan2(rel_y, rel_x) - heading + math.pi) % (2 * math.pi) - math.pi
            asteroid_alignment = math.cos(relative_bearing)
        else:
            asteroid_alignment = 0.0

        ship_vx, ship_vy = ship_state["velocity"][0], ship_state["velocity"][1]
        ship_speed = math.hypot(ship_vx, ship_vy)
        try:
            ship_radius = float(ship_state["radius"])
        except KeyError:
            ship_radius = SHIP_RADIUS
        try:
            mines = game_state["mines"]
        except KeyError:
            mines = []
        mine_to_escape = None
        closest_mine_distance = float('inf')
        escape_radius = MINE_BLAST_RADIUS + ship_radius + THREAT_SAFETY_MARGIN
        for mine in mines:
            if mine["remaining_time"] <= 0.0:
                continue
            mine_dx = self._wrapped_delta(mine["position"][0] - ship_x, map_width)
            mine_dy = self._wrapped_delta(mine["position"][1] - ship_y, map_height)
            mine_distance = math.hypot(mine_dx, mine_dy)
            if mine_distance <= escape_radius and mine_distance < closest_mine_distance:
                mine_to_escape = (mine, mine_distance, mine_dx, mine_dy)
                closest_mine_distance = mine_distance

        threat = self._find_approaching_threat(
            asteroids,
            (ship_x, ship_y),
            (ship_vx, ship_vy),
            (map_width, map_height),
            ship_radius,
        )

        if mine_to_escape is not None:
            _mine, movement_distance, movement_dx, movement_dy = mine_to_escape
            movement_bearing = (
                math.atan2(movement_dy, movement_dx) - heading + math.pi
            ) % (2 * math.pi) - math.pi
            target_alignment = math.cos(movement_bearing)
            movement_goal = 0.0
            center_target = False
        elif threat is not None:
            _threat_asteroid, movement_distance, movement_dx, movement_dy = threat
            movement_bearing = (
                math.atan2(movement_dy, movement_dx) - heading + math.pi
            ) % (2 * math.pi) - math.pi
            target_alignment = math.cos(movement_bearing)
            movement_goal = 0.0
            center_target = False
        elif nearest is not None and nearest_d <= self.g["near_hi"]:
            movement_distance = nearest_d
            target_alignment = asteroid_alignment
            movement_goal = 0.0
            center_target = False
        else:
            target_dx = self._wrapped_delta(map_width / 2 - ship_x, map_width)
            target_dy = self._wrapped_delta(map_height / 2 - ship_y, map_height)
            movement_distance = math.hypot(target_dx, target_dy)
            target_bearing = (math.atan2(target_dy, target_dx) - heading + math.pi) % (2 * math.pi) - math.pi
            target_alignment = math.cos(target_bearing)
            movement_goal = 1.0
            center_target = True

        if center_target and movement_distance <= CENTER_ARRIVAL_RADIUS:
            thrust = 0.0
        else:
            thrust = self._run(
                self.movement_sim,
                {'asteroid_distance': min(movement_distance, 800.0),
                 'ship_speed': min(ship_speed, 400.0),
                 'target_alignment': target_alignment,
                 'movement_goal': movement_goal},
                'ship_thrust', 0.0)
        thrust = max(-THRUST_MAX, min(THRUST_MAX, thrust * self.g["thrust_scale"]))

        if nearest is None:
            return float(thrust), 0.0, False, False

        if aim_target is None:
            raise RuntimeError("an asteroid exists but no aiming target was selected")

        # Mines (fuzzy) 
        drop_mine = False
        try:
            mines_left = ship_state["mines_remaining"]
        except (KeyError, AttributeError, TypeError):
            mines_left = 0
        gap_frames = int(self.g["mine_gap_s"] * 30)
        if mines_left > 0 and self._frame - self._last_mine_frame >= gap_frames:
            asteroid_vx, asteroid_vy = nearest["velocity"][0], nearest["velocity"][1]
            delta_time = float(game_state["delta_time"])
            mine_x = (ship_x + ship_vx * delta_time) % map_width
            mine_y = (ship_y + ship_vy * delta_time) % map_height
            fuse_end = MINE_FUSE_SECONDS + delta_time
            future_x = (ax + asteroid_vx * fuse_end) % map_width
            future_y = (ay + asteroid_vy * fuse_end) % map_height
            future_dx = self._wrapped_delta(future_x - mine_x, map_width)
            future_dy = self._wrapped_delta(future_y - mine_y, map_height)
            future_distance = math.hypot(future_dx, future_dy)
            asteroid_heading_toward_ship = rel_x * asteroid_vx + rel_y * asteroid_vy < 0
            asteroid_incoming = (
                asteroid_heading_toward_ship
                and future_distance <= MINE_BLAST_RADIUS + nearest["radius"]
            )

            m = self._run(
                self.mine_sim,
                {'mine_distance': min(nearest_d, 800.0),
                 'mine_speed': min(ship_speed, 240.0),
                 'asteroid_alignment': asteroid_alignment,
                 'asteroid_incoming': float(asteroid_incoming),
                 'ship_thrust_fraction': thrust / THRUST_MAX},
                'mine_output', 0.0)
            if m >= 0.5:
                drop_mine = True
                self._last_mine_frame = self._frame

        # Targeting (intercept time from relative motion)
        aim_asteroid, _aim_distance, aim_rel_x, aim_rel_y = aim_target
        avx, avy = aim_asteroid["velocity"][0], aim_asteroid["velocity"][1]

        a = avx ** 2 + avy ** 2 - BULLET_SPEED ** 2
        b = 2 * (aim_rel_x * avx + aim_rel_y * avy)
        c = aim_rel_x ** 2 + aim_rel_y ** 2
        bullet_t = 0.0

        #Relative velocity of asteroid to ship instead of absolute velocity, to avoid overshooting the target
        #rvx = avx - ship_vx
        #rvy = avy - ship_vy

        #a = rvx ** 2 + rvy ** 2 - BULLET_SPEED ** 2
        #b = 2 * (rel_x * rvx + rel_y * rvy)
        #c = rel_x ** 2 + rel_y ** 2


        if abs(a) > 1e-9:
            disc = b ** 2 - 4 * a * c
            if disc >= 0:
                root = math.sqrt(disc)
                positive = [t for t in ((-b - root) / (2 * a), (-b + root) / (2 * a)) if t > 0]
                if positive:
                    bullet_t = min(positive)
        elif abs(b) > 1e-9:
            t = -c / b
            if t > 0:
                bullet_t = t

        t_hit = bullet_t + 1 / 30
        future_rel_x = self._wrapped_delta(aim_rel_x + avx * t_hit, map_width)
        future_rel_y = self._wrapped_delta(aim_rel_y + avy * t_hit, map_height)
        target_angle = math.atan2(future_rel_y, future_rel_x)
        theta = target_angle - math.radians(ship_state["heading"])
        theta = (theta + math.pi) % (2 * math.pi) - math.pi

        bullet_t = float(np.clip(bullet_t, 0.0, 0.998))
        theta_in = float(np.clip(theta, -math.pi / 30, math.pi / 30 - 0.002))

        try:
            sim = self.targeting_sim
            sim.input['bullet_time'] = bullet_t
            sim.input['theta_delta'] = theta_in
            sim.compute()
            turn_rate = float(sim.output['ship_turn'])
            fire = float(sim.output['ship_fire']) >= 0
        except Exception:
            turn_rate = math.copysign(180.0, theta)
            fire = False
        hit_tolerance = math.atan2(
            aim_asteroid["radius"],
            max(math.hypot(future_rel_x, future_rel_y), 1e-6),
        )

        return float(thrust), float(turn_rate), bool(fire), bool(drop_mine)

    @property
    def name(self) -> str:
        return "SnoopyFlyingAce"


# (number of asteroids, random seed). Same cases for every individual so the
# comparison between individuals is fair.
TRAIN_CASES = [(8, 1), (12, 2)]
TRAIN_TIME_LIMIT = 60          # simulated seconds per game; matches the real tests, so deaths show up

def make_game():
    settings = {'perf_tracker': False,
                'graphics_type': GraphicsType.NoGraphics,
                'realtime_multiplier': 0,
                'graphics_obj': None,
                'frequency': 30}
    if TrainerEnvironment is not None:
        return TrainerEnvironment(settings=settings)
    return KesslerGame(settings=settings)

def make_scenario(num_asteroids, time_limit):
    return Scenario(name=f'train_{num_asteroids}',
                    num_asteroids=num_asteroids,
                    ship_states=[
                        {'position': (400, 400), 'angle': 90, 'lives': 3, 'team': 1, 'mines_remaining': 3},
                    ],
                    map_size=(1000, 800),
                    time_limit=time_limit,
                    ammo_limit_multiplier=0,      # unlimited bullets
                    stop_if_no_ammo=False)

def evaluate(genes):
    """Average fitness of one gene list over the training cases."""
    total = 0.0
    try:
        for num_asteroids, seed in TRAIN_CASES:
            random.seed(seed)
            np.random.seed(seed)
            game = make_game()
            score, _ = game.run(scenario=make_scenario(num_asteroids, TRAIN_TIME_LIMIT),
                                controllers=[SnoopyFlyingAce(genes)])
            team = score.teams[0]
            # Reward kills and accuracy, punish deaths.
            total += team.asteroids_hit + 20.0 * team.accuracy - 15.0 * team.deaths
        return total / len(TRAIN_CASES)
    except Exception as exc:
        print('evaluation failed:', repr(exc))
        return -1000.0


# ---------------------------------------------------------------- GA ops
def clip_genes(genes):
    return [min(max(v, lo), hi) for v, (_n, _d, lo, hi) in zip(genes, GENE_SPEC)]


def random_near_default(sigma=0.15):
    return clip_genes([d + random.gauss(0, sigma * (hi - lo)) for (_n, d, lo, hi) in GENE_SPEC])

def crossover(a, b, alpha=0.25):
    child = []
    for x, y in zip(a, b):
        lo, hi = min(x, y), max(x, y)
        span = hi - lo
        child.append(random.uniform(lo - alpha * span, hi + alpha * span))
    return clip_genes(child)


def mutate(genes, rate=0.25, sigma=0.12):
    out = list(genes)
    for i, (_n, _d, lo, hi) in enumerate(GENE_SPEC):
        if random.random() < rate:
            out[i] += random.gauss(0, sigma * (hi - lo))
    return clip_genes(out)

def tournament(pop, fit, k=3):
    best = max(random.sample(range(len(pop)), k), key=lambda i: fit[i])
    return pop[best]

def save(best, fitness, generation):
    with open('best_genes.json', 'w') as f:
        json.dump({'generation': generation, 'fitness': fitness,
                   'names': [g[0] for g in GENE_SPEC], 'genes': best}, f, indent=2)


def main():
    pop_size = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    generations = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    elite = 2
    random.seed(0)

    # Start from the current best genes AND the GENE_SPEC defaults.
    spec_defaults = [g[1] for g in GENE_SPEC]
    pop = [list(DEFAULT_GENES), spec_defaults] + [random_near_default() for _ in range(pop_size - 2)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    best, best_fit = None, -1e18

    try:
        with Pool(workers) as pool:
            for gen in range(generations):
                t0 = time.time()
                fit = pool.map(evaluate, pop)
                order = sorted(range(len(pop)), key=lambda i: fit[i], reverse=True)
                if fit[order[0]] > best_fit:
                    best, best_fit = list(pop[order[0]]), fit[order[0]]
                save(best, best_fit, gen)
                print(f'gen {gen + 1}/{generations}  best={best_fit:.2f}  '
                      f'mean={sum(fit) / len(fit):.2f}  ({time.time() - t0:.0f}s)', flush=True)

                nxt = [list(pop[i]) for i in order[:elite]]
                while len(nxt) < pop_size:
                    nxt.append(mutate(crossover(tournament(pop, fit), tournament(pop, fit))))
                pop = nxt
    except KeyboardInterrupt:
        print('\nstopped early, using best so far')

    if best is not None:
        print('\nPaste this into snoopy_flying_ace.py (replace the DEFAULT_GENES line):')
        print('DEFAULT_GENES = ' + repr([round(v, 4) for v in best]))

if __name__ == '__main__':
    main()