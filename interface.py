"""SuperJump's in-game interface. All tracker and run values come from the game."""
import math
import time
from effects import PALETTE, spark
from functools import lru_cache

import pygame

INK = (21, 32, 51)
EDGE = (65, 87, 104)
WHITE = (249, 248, 230)
MUTED = (180, 202, 207)
MINT = (120, 236, 177)
GOLD = (255, 210, 88)
CORAL = (255, 147, 120)


class Interface:
    def __init__(self, screen):
        self.screen = screen
        self.buttons = {"jump": pygame.Rect(524, 10, 120, 58), "punch": pygame.Rect(652, 10, 130, 58)}
        self.hover = dict.fromkeys(self.buttons, 0.)
        self.mouse_jump = False
        self.fonts = {size: pygame.font.Font(None, size) for size in (18, 20, 24, 32, 48, 68)}
        self.scrim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        self.scrim.fill((9, 18, 31, 165))

    @lru_cache(maxsize=256)
    def glyphs(self, text, size, color):
        return self.fonts[size].render(text, True, color)

    def label(self, text, x, y, size=24, color=WHITE, center=False):
        image = self.glyphs(str(text), size, color)
        rect = image.get_rect(midtop=(x, y)) if center else image.get_rect(topleft=(x, y))
        self.screen.blit(image, rect)

    def panel(self, x, y, w, h, accent=MINT):
        # Stepped corners echo the block and pipe silhouettes in the level.
        points = [(x+6,y),(x+w-6,y),(x+w,y+6),(x+w,y+h-6),
                  (x+w-6,y+h),(x+6,y+h),(x,y+h-6),(x,y+6)]
        pygame.draw.polygon(self.screen, INK, points)
        pygame.draw.lines(self.screen, EDGE, True, points, 2)
        pygame.draw.line(self.screen, accent, (x+8,y), (x+42,y), 3)

    def hud(self, game):
        self.panel(12, 10, 502, 58)
        values = [('SCORE', f'{game.score:06d}', WHITE), ('COINS', game.coins, GOLD),
                  ('LIVES', game.lives, CORAL), ('TIME', f'{max(0,int(game.time_left)):03d}', WHITE)]
        for x, (name, value, color) in zip((27,177,266,346), values):
            self.label(name, x, 17, 20, MUTED)
            self.label(value, x, 34, 32, color)
        self.label('P', 470, 23, 24, GOLD)
        self.label('Pause', 452, 43, 20)
        progress = min(1, max(0, game.player.x / game.level.flag_x))
        pygame.draw.rect(self.screen, EDGE, (20, 65, 486, 3))
        pygame.draw.rect(self.screen, MINT, (20, 65, int(486*progress), 3))
        y = 78
        if game.challenge:
            name = game.challenge['name']
            target = game.challenge['score']
            msg = f'New record!   {name}  /  {target:06d}' if game.record_beaten else f'Beat {name}  /  {target:06d}'
            self.chip(msg, 12, y, GOLD)
            y += 36
        if game.active_power:
            self.chip(f'{game.active_power.upper()}   {max(0, int(game.power_timer + .99))}s', 12, y, MINT)
            width = self.fonts[24].size(f'{game.active_power.upper()}   {max(0, int(game.power_timer + .99))}s')[0]+12
            pygame.draw.rect(self.screen,EDGE,(20,y+27,width,3))
            pygame.draw.rect(self.screen,PALETTE[game.active_power],(20,y+27,int(width*game.power_fraction),3))
            y += 36
        if game.shield:
            self.chip('Shield ready', 12, y, MINT)

        g = game.gest
        x = 794
        camera = game.vstate.camera_ok
        self.panel(x, 10, 218, 139 if camera else 70)
        self.label('TRACKER', x+12, 19, 20, MINT)
        self.label('Q  /  Scan QR', x+110, 19, 20)
        if not camera:
            status = 'Opening camera...' if game.worker.is_alive() else 'Camera offline'
            self.label(status, x+12, 39, 24)
            self.label('Keyboard controls available', x+12, 60, 20, MUTED)
            return
        if g.preview_surface is not None:
            self.screen.blit(pygame.transform.scale(g.preview_surface,(80,60)),(x+12,43))
        self.label('FACE', x+104, 43, 20, MUTED)
        face = 'Find face'
        if g.face:
            face = 'Jump' if g.mouth_open else {-1:'Move left', 0:'Centered', 1:'Move right'}[g.move]
        self.label(face, x+104, 59, 24, MINT if g.face else GOLD)
        self.label('HAND', x+104, 86, 20, MUTED)
        self.label(('FIST / PUNCH' if g.fist else 'Hand ready') if g.hand else 'Find hand',
                   x+104, 102, 20, MINT if g.hand else GOLD)
        self.label(f'Tracking {game.vstate.fps:2.0f} FPS', x+12, 128, 18, MUTED)
        if g.calibrating:
            self.chip('Calibration: face forward and close your mouth', 12, y + (36 if game.shield else 0), GOLD)

    def controls(self, game):
        player = game.player
        for action, rect in self.buttons.items():
            attack = action == "punch"
            powered = attack and game.active_power in ("fire", "wizard")
            name = (game.active_power if powered else ("BIG PUNCH" if attack else "JUMP")).upper()
            color = PALETTE[game.active_power] if powered else MINT
            progress = player.punch_ready if attack else float(player.on_ground or player.coyote > 0)
            pressed = player.punch_timer > 0 if attack else player.jumping
            enabled = game.state == "play" and not game.paused and not game.scanning
            hover = enabled and rect.collidepoint(game.mouse_pos)
            dt = min(.05, game.clock.get_time()/1000.)
            self.hover[action] += (float(hover)-self.hover[action])*(1-math.exp(-dt*18))
            offset = 2 if pressed else -round(self.hover[action]*2)
            x,y = rect.x,rect.y+offset
            self.panel(x,y,rect.w,rect.h,color if progress>=1 else EDGE)
            self.label(name,x+10,y+8,24,color)
            status = "Ready" if progress>=1 else ("Recovering" if attack else "Airborne")
            self.label(status,x+10,y+31,20,WHITE if progress>=1 else MUTED)
            pygame.draw.rect(self.screen,EDGE,(x+8,y+52,rect.w-16,3))
            pygame.draw.rect(self.screen,color,(x+8,y+52,int((rect.w-16)*progress),3))

    def chip(self, text, x, y, color):
        width = self.fonts[24].size(text)[0] + 28
        self.panel(x, y, width, 30, color)
        self.label(text, x+14, y+6, 24, color)

    def scan(self, game):
        self.panel(282, 74, 460, 422)
        self.label('Scan a challenge', 512, 97, 48, center=True)
        preview = game.gest.preview_surface
        frame = pygame.Rect(356, 155, 312, 234)
        pygame.draw.rect(self.screen, EDGE, frame)
        if preview is not None:
            self.screen.blit(pygame.transform.scale(preview, frame.size), frame)
        for corner, dx, dy in [(frame.topleft,1,1),(frame.topright,-1,1),
                               (frame.bottomleft,1,-1),(frame.bottomright,-1,-1)]:
            x,y = corner
            pygame.draw.lines(self.screen, MINT, False, [(x+18*dx,y),(x,y),(x,y+18*dy)],4)
        self.label('Hold the whole QR code inside the frame.',512,410,24,center=True)
        self.label('Drop a challenge PNG here   /   Q to cancel',512,450,20,MUTED,True)

    def pause(self):
        self.panel(262, 130, 500, 310)
        self.label('Paused', 296, 158, 68)
        for i,(action,gesture) in enumerate([('MOVE','Tilt your head left or right'),
                                             ('JUMP','Open your mouth; hold for height'),
                                             ('PUNCH','Make a fist')]):
            y = 239 + i*36
            self.label(action,296,y,20,MINT)
            self.label(gesture,396,y,24)
        self.label('P Resume',296,377,24,GOLD)
        self.label('S Settings',426,377,24,GOLD)
        self.label('I Instructions',576,377,24,GOLD)
        self.label('Q Scan QR      C Recalibrate',296,408,20,GOLD)
        self.label('Esc Resume',540,408,20,GOLD)

    def lobby(self, game):
        self.panel(212, 58, 600, 460)
        self.label('SUPERJUMP', 512, 82, 68, GOLD, True)
        self.label('Face and hand platform adventure', 512, 148, 24, MUTED, True)
        for i, text in enumerate(('PLAY', 'SETTINGS', 'INSTRUCTIONS', 'QUIT')):
            y = 210 + i * 68
            rect = pygame.Rect(332, y, 360, 52)
            hover = rect.collidepoint(game.mouse_pos)
            self.panel(rect.x, rect.y, rect.w, rect.h, GOLD if hover else MINT)
            self.label(text, rect.centerx, rect.y + 11, 32, GOLD if hover else WHITE, True)

    def settings(self, game):
        self.panel(212, 78, 600, 420)
        self.label('SETTINGS', 512, 108, 48, GOLD, True)
        self.label('Background Music', 280, 198, 24)
        self.label('Sound Effects', 280, 290, 24)
        for y, value in ((224, game.sounds.music_volume), (316, game.sounds.effects_volume)):
            pygame.draw.rect(self.screen, EDGE, (280, y, 464, 10), border_radius=5)
            pygame.draw.rect(self.screen, MINT, (280, y, int(464 * value), 10), border_radius=5)
            pygame.draw.circle(self.screen, GOLD, (280 + int(464 * value), y + 5), 12)
        self.label('MUTE', 680, 198, 20, CORAL if game.sounds.music_muted else MUTED)
        self.label('MUTE', 680, 290, 20, CORAL if game.sounds.effects_muted else MUTED)
        self.label('ESC / BACK', 512, 422, 24, GOLD, True)

    def instructions(self):
        self.panel(212, 78, 600, 420)
        self.label('INSTRUCTIONS', 512, 108, 48, GOLD, True)
        instructions = (
            ('MOVE', 'Tilt your head left or right'),
            ('JUMP', 'Open your mouth; hold for extra height'),
            ('PUNCH', 'Make a fist'),
            ('KEYBOARD', 'A/D, arrows, Space, F, C, R, P'),
            ('ESC', 'Resume, go back, or quit'),
        )
        for i, (action, text) in enumerate(instructions):
            y = 178 + i * 48
            self.label(action, 280, y, 20, MINT)
            self.label(text, 390, y, 22)
        self.label('ESC / BACK', 512, 442, 24, GOLD, True)

    def result(self, game):
        win = game.state == 'win'
        accent = GOLD if win else CORAL
        self.panel(110, 114, 804, 350, accent)
        age = game.state_timer
        lift = round(12*math.exp(-8*age))
        self.label('Course clear!' if win else 'Game over',142,148+lift,68,accent)
        if win:
            for i in range(12):
                phase = (age*.38 + i*.17) % 1
                x = 136+i*38 + math.sin(phase*5+i)*8
                spark(self.screen,(x,118+phase*23),3+i%3,(GOLD,MINT,CORAL)[i%3])
        else:
            length = round(185*(1-math.exp(-5*age)))
            pygame.draw.line(self.screen,CORAL,(144,211),(144+length,211),2)
        self.label('RUN SCORE',144,237,20,MUTED)
        self.label(f'{game.run_score():06d}',142,256,48)
        if game.challenge:
            target = game.challenge['score']
            self.label('New record!' if game.record_beaten else f'Target  {target:06d}',144,308,24,GOLD)
        if game.state_timer > 2:
            self.label('Next course' if win else 'Try again',144,355,32)
            self.label('Open mouth, make a fist, or press Space.',144,389,24)
        self.label('Q  /  Scan another challenge',144,427,20,MUTED)
        self.label('SHARE THIS COURSE',766,137,24,GOLD,True)
        if game.qr_surface is not None:
            self.screen.blit(game.qr_surface,game.qr_surface.get_rect(center=(766,280)))
        elif game.qr_error:
            self.label('QR unavailable',766,266,24,CORAL,True)
        self.label(f'Course seed   {game.seed}',766,400,24,center=True)
        if game.qr_path:
            self.label('QR saved in challenges/',766,427,20,MUTED,True)

    def draw(self, game):
        if getattr(game, 'menu', None) == 'lobby':
            self.screen.blit(self.scrim, (0, 0))
            self.lobby(game)
            return
        if getattr(game, 'menu', None) == 'settings':
            self.screen.blit(self.scrim, (0, 0))
            self.settings(game)
            return
        if getattr(game, 'menu', None) == 'instructions':
            self.screen.blit(self.scrim, (0, 0))
            self.instructions()
            return
        if getattr(game, 'menu', None) == 'pause':
            self.screen.blit(self.scrim, (0, 0))
            self.pause()
            return
        self.hud(game)
        self.controls(game)
        if game.scanning or game.paused or game.state in ('win','gameover'):
            self.screen.blit(self.scrim,(0,0))
            if game.scanning:
                self.scan(game)
            elif game.paused:
                self.pause()
            else:
                self.result(game)
        if game.notice and time.monotonic() < game.notice_until:
            width = self.fonts[24].size(game.notice)[0] + 28
            self.chip(game.notice,(1024-width)//2,530,GOLD)
