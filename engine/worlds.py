"""The two worlds LeWorldModel was trained on: physics and drawing.

Reproduces the environments of github.com/galilai-group/stable-worldmodel (MIT) with their default
settings: the model only understands pictures drawn exactly like the ones it learned from.
A state is a list of numbers; positions are in the units of each world (512 for Push-T, 224 for TwoRoom).
"""
import math, os
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402
import pymunk  # noqa: E402
from pymunk.space_debug_draw_options import SpaceDebugColor  # noqa: E402

BLOCK = 5  # moves per prediction: the model sees one frame every five


class TwoRoom:
    """state = agent x, y. A move is a direction: at most 5 units per axis."""
    name, size, speed, radius = "tworooms", 224, 5.0, 7.0
    # mean and spread of the training actions (fracapuano/lewm-tworoom-c25, normalization.json)
    mean, std = np.array([.0030934, -.0529825], np.float32), np.array([.8675478, .8686388], np.float32)
    start, goal = [70.0, 80.0], [145.0, 50.0]
    door = 49

    def __init__(self, state, agent=(255, 0, 0)):
        self.color = agent
        self.set(state)

    def set(self, state):
        self.p = np.array([min(max(float(v), 21.0), 203.0) for v in state[:2]])
        if 100 <= self.p[0] <= 124 and not self.in_door(self.p[1]):  # inside the wall
            self.p[0] = 99.5 if self.p[0] < 112 else 124.5

    def state(self):
        return self.p.tolist()

    def recolor(self, agent):
        self.color = agent

    def in_door(self, y):
        return self.door - 14 - 1.75 <= y <= self.door + 14 + 1.75

    def step(self, a):
        q = np.clip(self.p + np.clip(a, -1, 1) * self.speed, 21, 203)
        if not self.in_door(q[1]):  # wall from 107 to 117, plus the radius
            if self.p[0] < 112 and q[0] > 100:
                q[0] = 99.5
            elif self.p[0] >= 112 and q[0] < 124:
                q[0] = 124.5
        self.p = q

    def towards(self, x, y):
        """The move that heads to a point."""
        d = np.array([x, y]) - self.p
        far = np.linalg.norm(d)
        return d / max(far, self.speed)

    def frame(self):
        g = np.arange(224)
        img = np.full((224, 224, 3), 255, np.float32)
        img[(g < self.door - 14) | (g > self.door + 14), 107:118] = 0
        for a, b in ((10, 14), (210, 214)):
            img[a:b] = 0
            img[:, a:b] = 0
        dot = np.exp(-((g - self.p[0]) ** 2 + (g[:, None] - self.p[1]) ** 2) / (2 * self.radius ** 2))
        dot = (dot / dot.max())[..., None].astype(np.float32)
        return (img * (1 - dot) + np.array(self.color, np.float32) * dot).astype(np.uint8)

    @staticmethod
    def reached(s, g):
        return math.dist(s, g) < 16

    @classmethod
    def random(cls, rng):
        if rng.random() < .1:  # the doorway is small but matters: visit it often
            return [rng.uniform(95, 129), rng.uniform(cls.door - 15, cls.door + 15)]
        while True:
            x, y = rng.uniform(21, 203, 2)
            if not 100 <= x <= 124:
                return [x, y]

    # what the readout looks for in the 192 numbers: the readable quantities of a state
    labels = ["agent x", "agent y"]
    targets = staticmethod(lambda s: [s[0] / 224, s[1] / 224])
    untargets = staticmethod(lambda v: [v[0] * 224, v[1] * 224])


class _Draw(pymunk.SpaceDebugDrawOptions):
    """The original drawing: light inside, darker thick border."""
    def __init__(self, surface):
        self.surface = surface
        super().__init__()

    @staticmethod
    def light(c):
        r, g, b, a = (min(1.2 * v, 255) for v in (c.r, c.g, c.b, c.a))
        return SpaceDebugColor(r, g, b, a).as_int()

    def draw_circle(self, pos, angle, radius, outline_color, fill_color):
        p = round(pos[0]), round(pos[1])
        pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius))
        pygame.draw.circle(self.surface, self.light(fill_color), p, round(radius - 4))

    def draw_segment(self, a, b, color):
        pygame.draw.aalines(self.surface, color.as_int(), False, [tuple(map(round, a)), tuple(map(round, b))])

    def draw_fat_segment(self, a, b, radius, outline_color, fill_color):
        p1, p2, c = tuple(map(round, a)), tuple(map(round, b)), fill_color.as_int()
        r = round(max(1, radius * 2))
        pygame.draw.lines(self.surface, c, False, [p1, p2], r)
        o = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
        if r <= 2 or o == [0, 0]:
            return
        k = radius / math.hypot(*o)
        o = [round(o[0] * k), round(o[1] * k)]
        pygame.draw.polygon(self.surface, c, [(p1[0] - o[0], p1[1] - o[1]), (p1[0] + o[0], p1[1] + o[1]),
                                              (p2[0] + o[0], p2[1] + o[1]), (p2[0] - o[0], p2[1] - o[1])])
        pygame.draw.circle(self.surface, c, p1, round(radius))
        pygame.draw.circle(self.surface, c, p2, round(radius))

    def draw_polygon(self, verts, radius, outline_color, fill_color):
        ps = [tuple(map(round, v)) for v in verts]
        pygame.draw.polygon(self.surface, self.light(fill_color), ps + ps[:1])
        for i, v in enumerate(verts):
            self.draw_fat_segment(v, verts[(i + 1) % len(verts)], 2, fill_color, fill_color)

    def draw_dot(self, size, pos, color):
        pygame.draw.circle(self.surface, color.as_int(), (round(pos[0]), round(pos[1])), round(size))


def shrink(img, n):
    """Bilinear resize with aligned pixel centers, no smoothing: what cv2.resize does by default."""
    c = np.clip((np.arange(n) + .5) * len(img) / n - .5, 0, len(img) - 1)
    i = np.minimum(c.astype(int), len(img) - 2)
    f = (c - i).astype(np.float32)
    img = img.astype(np.float32)
    img = img[i] * (1 - f)[:, None, None] + img[i + 1] * f[:, None, None]
    img = img[:, i] * (1 - f)[None, :, None] + img[:, i + 1] * f[None, :, None]
    return np.rint(img).astype(np.uint8)


class PushT:
    """state = agent x, y, block x, y, angle, agent speed x, y. A move is a displacement, in units of 100."""
    name, size = "pusht", 512
    # mean and spread of the training actions (latenthorizon/lewm-pusht, config.json)
    mean, std = np.array([-.0078124, .0068606], np.float32), np.array([.2082265, .206513], np.float32)
    start, goal = [150.0, 230.0, 235.0, 250.0, 0.6, 0.0, 0.0], [330.0, 215.0, 256.0, 256.0, math.pi / 4, 0.0, 0.0]
    TEE = ([(-60, 30), (60, 30), (60, 0), (-60, 0)], [(-15, 30), (-15, 120), (15, 120), (15, 30)])

    def __init__(self, state, agent=(65, 105, 225), block=(119, 136, 153)):
        self.space = s = pymunk.Space()
        s.damping = 0
        for a, b in (((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))):
            wall = pymunk.Segment(s.static_body, a, b, 2)
            wall.color = pygame.Color("LightGray")
            s.add(wall)
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        circle = pymunk.Circle(self.agent, 15)
        circle.color = pygame.Color(*agent)
        s.add(self.agent, circle)
        inertia = 2 * pymunk.moment_for_poly(1, self.TEE[0])  # the first part twice: as in the original
        self.block = pymunk.Body(1, inertia)
        parts = [pymunk.Poly(self.block, v) for v in self.TEE]
        for p in parts:
            p.color = pygame.Color(*block)
        self.block.center_of_gravity = (parts[0].center_of_gravity + parts[1].center_of_gravity) / 2
        s.add(self.block, *parts)
        self.set(state)

    def set(self, state):
        s = [float(v) for v in state]
        self.agent.velocity = tuple(s[5:7])
        self.agent.position = tuple(min(max(v, 22), 490) for v in s[:2])
        self.block.velocity, self.block.angular_velocity = (0, 0), 0
        self.block.angle = s[4]
        self.block.position = tuple(min(max(v, 40), 472) for v in s[2:4])
        self.space.step(.01)

    def state(self):
        return [*self.agent.position, *self.block.position, self.block.angle % (2 * math.pi), *self.agent.velocity]

    def recolor(self, agent):
        next(iter(self.agent.shapes)).color = pygame.Color(*agent)

    def step(self, a):
        target = self.agent.position + pymunk.Vec2d(float(a[0]), float(a[1])) * 100
        for _ in range(10):  # a spring with friction pulls the agent towards the target
            self.agent.velocity += (100 * (target - self.agent.position) - 20 * self.agent.velocity) * .01
            self.space.step(.01)

    def towards(self, x, y):
        d = np.clip(np.array([x, y]), 22, 490) - np.array(self.agent.position)
        return d / max(np.linalg.norm(d) / .35, 100)  # at most 35 units per move, a usual pace in the data

    def frame(self):
        canvas = pygame.Surface((512, 512))
        canvas.fill((255, 255, 255))
        c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
        for part in self.TEE:  # the green T is a drawing: always there, always in the same place
            pts = [(round(256 + c * x - s * y), round(256 + s * x + c * y)) for x, y in part]
            pygame.draw.polygon(canvas, pygame.Color("LightGreen"), pts)
        self.space.debug_draw(_Draw(canvas))
        return shrink(pygame.surfarray.array3d(canvas).transpose(1, 0, 2), 224)

    @staticmethod
    def reached(s, g):
        turn = abs(s[4] - g[4]) % (2 * math.pi)
        return math.dist(s[:4], g[:4]) < 20 and min(turn, 2 * math.pi - turn) < math.pi / 9

    @staticmethod
    def random(rng):
        while True:
            block, angle = rng.uniform(130, 390, 2), rng.uniform(0, 2 * math.pi)
            if rng.random() < .5:  # near the green T the model tells apart much finer differences: more examples there
                block, angle = 256 + rng.normal(0, 25, 2), (math.pi / 4 + rng.normal(0, .35)) % (2 * math.pi)
            agent = block + rng.uniform(-170, 170, 2) * rng.choice([.6, 1])  # often close to the block
            local = agent - block  # agent outside the block, checked in the block's own axes
            x, y = local[0] * math.cos(angle) + local[1] * math.sin(angle), local[1] * math.cos(angle) - local[0] * math.sin(angle)
            if (agent > 25).all() and (agent < 487).all() and not (abs(x) < 77 and -17 < y < 47 or abs(x) < 32 and -17 < y < 137):
                return [*agent, *block, angle, 0.0, 0.0]

    labels = ["agent x", "agent y", "block x", "block y", "sin angle", "cos angle"]
    targets = staticmethod(lambda s: [s[0] / 512, s[1] / 512, s[2] / 512, s[3] / 512, math.sin(s[4]), math.cos(s[4])])
    untargets = staticmethod(lambda v: [v[0] * 512, v[1] * 512, v[2] * 512, v[3] * 512, math.atan2(v[4], v[5]) % (2 * math.pi)])


WORLDS = {w.name: w for w in (PushT, TwoRoom)}


def normalize(world, moves):
    """Moves (..., 5, 2) in world units -> (..., 10) as the model wants them."""
    m = (np.asarray(moves, np.float32) - world.mean) / world.std
    return m.reshape(*m.shape[:-2], BLOCK * 2)


def denormalize(world, a):
    return a.reshape(*a.shape[:-1], BLOCK, 2) * world.std + world.mean
