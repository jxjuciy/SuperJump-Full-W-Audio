"""Bounded, world-space effects driven by simulation time."""
import math
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import pygame

PALETTE = {
    "fire": (255, 132, 62), "wizard": (190, 145, 255),
    "shield": (99, 215, 255), "superjump": (114, 239, 149),
    "star": (255, 217, 93), "punch": (255, 231, 169),
    "hurt": (255, 109, 109), "dust": (214, 191, 129)
}


@lru_cache(maxsize=48)
def glow(kind, radius):
    s = pygame.Surface((radius * 2 + 1, radius * 2 + 1), pygame.SRCALPHA)
    for r in range(radius, 0, -2):
        alpha = int(92 * (1 - r / radius) ** 1.4) + 4
        pygame.draw.circle(s, (*PALETTE[kind], alpha), (radius, radius), r)
    return s


def halo(surface, pos, kind, radius):
    img = glow(kind, radius)
    surface.blit(img, img.get_rect(center=pos))


def spark(surface, pos, radius, color):
    x, y = pos
    r = radius
    pygame.draw.polygon(surface, color, [(x,y-r),(x+2,y-2),(x+r,y),(x+2,y+2),
                                       (x,y+r),(x-2,y+2),(x-r,y),(x-2,y-2)])


@dataclass
class Impact:
    x: float
    y: float
    kind: str
    strength: float
    age: float = 0


class Effects:
    def __init__(self):
        self.impacts = deque(maxlen=32)
        self.bolts = deque(maxlen=8)
        self.time = self.shake = self.cinematic = 0.

    def update(self, dt):
        self.time += dt
        self.shake = max(0., self.shake - dt * 22)
        self.cinematic = max(0., self.cinematic - dt)
        while self.bolts and self.time-self.bolts[0][0] > .14:
            self.bolts.popleft()
        for hit in self.impacts:
            hit.age += dt
        while self.impacts and self.impacts[0].age >= .38:
            self.impacts.popleft()

    def emit(self, x, y, kind, strength=1., shake=0):
        self.impacts.append(Impact(x, y, kind, strength))
        self.shake = max(self.shake, min(4, shake))

    def offset(self):
        # Two-axis damped shake; the HUD is drawn after the world and stays steady.
        x = round(self.shake * math.sin(self.time * 124))
        y = round(self.shake * 0.62 * math.sin(self.time * 91 + 1.3))
        return x, y

    def ambient(self, s, cam):
        for i in range(14):
            x = (i * 191 - cam * .18 + self.time * (6 + i % 3)) % s.get_width()
            y = 108 + i * 73 % 294 + math.sin(self.time + i) * 8
            pygame.draw.line(s,(212,231,190),(x,y),(x+2,y-1),1)

    def arc(self, origin, target):
        self.bolts.append((self.time, origin, target))

    def draw(self, s, cam):
        for born, (x,y), (tx,ty) in self.bolts:
            points = []
            for i in range(9):
                f = i/8
                bend = math.sin(i*2.8 + born*30)*math.sin(math.pi*f)*9
                points.append((x+(tx-x)*f-cam, y+(ty-y)*f+bend))
            pygame.draw.lines(s, PALETTE["wizard"], False, points, 3)
            pygame.draw.lines(s, (251,235,255), False, points, 1)
        for hit in self.impacts:
            p = min(1., hit.age / .38)
            x,y = int(hit.x-cam), int(hit.y)
            if not -100 < x < s.get_width()+100:
                continue
            col = PALETTE[hit.kind]
            radius = int((8 + 28 * (1-(1-p)**2))*hit.strength)
            if p < .45:
                halo(s,(x,y),hit.kind,32)
                pygame.draw.circle(s,col,(x,y),radius,2)
            for i in range(7):
                a = i*math.tau/7 + hit.x % 2
                dx,dy = math.cos(a),math.sin(a)
                tail = radius - (1-p)*12
                pygame.draw.line(s,col,(x+dx*tail,y+dy*tail),(x+dx*radius,y+dy*radius),max(1,int(3*(1-p))))

    def aura(self, s, player, cam, kind):
        if not kind:
            return
        x,y = player.rect().move(-cam,0).center
        halo(s,(x,y),kind,42)
        angle = self.time*4
        if kind == "shield":
            for i in range(3):
                start = angle+i*math.tau/3
                pygame.draw.arc(s,PALETTE[kind],(x-29,y-40,58,80),start,start+1.65,2)
        else:
            for i in range(3):
                phase = (self.time*1.8 + i/3) % 1
                px = x + math.sin(angle+i*2)*23
                py = y + 24 - phase*54
                if kind == "star":
                    spark(s,(px,py),4,PALETTE[kind])
                elif kind == "superjump":
                    pygame.draw.lines(s,PALETTE[kind],False,[(px-3,py+3),(px,py),(px+3,py+3)],2)
                else:
                    pygame.draw.circle(s,PALETTE[kind],(px,py),2)

    def framing(self, s):
        if self.cinematic:
            h = int(9 * math.sin(math.pi * self.cinematic / .32))
            pygame.draw.rect(s,(37,28,61),(0,0,s.get_width(),h))
            pygame.draw.rect(s,(37,28,61),(0,s.get_height()-h,s.get_width(),h))
