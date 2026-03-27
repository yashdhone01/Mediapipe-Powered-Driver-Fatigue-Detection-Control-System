import pygame
import time
import random

class DrivingSimulator:
    def __init__(self):
        pygame.init()
        self.width, self.height = 400, 600
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Safety Auto-Brake Monitor Simulation")
        
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.SysFont("arial", 28, bold=True)
        self.font_small = pygame.font.SysFont("arial", 18)
        
        self.velocity = 5.0
        self.lane_y_offset = 0.0
        
        self.car_w, self.car_h = 60, 110
        self.car_x = (self.width - self.car_w) // 2
        self.car_y = self.height - 150
        
        self.unconscious_timer_start = None
        self.ignition_lock_start = None
        self.unc_stage = 0
        self.particles = []
        
        self.hazard_blink = False
        self.last_blink_time = time.time()
        
    def should_quit(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
        return False
        
    def update(self, driver_state, drowsy_count):
        current_time = time.time()
        should_hazard = False
        
        # Hazard Light Toggler
        if current_time - self.last_blink_time > 0.5:
            self.hazard_blink = not self.hazard_blink
            self.last_blink_time = current_time
            
        # --- TASK 1: IGNITION LOCK CHECK ---
        ignition_locked = False
        if self.ignition_lock_start is not None:
            if current_time - self.ignition_lock_start < 30.0:
                ignition_locked = True
                self.velocity = 0.0 # Absolute engine lock natively enforced
            else:
                self.ignition_lock_start = None # 30s elapsed, engine unlocks securely
                
        if ignition_locked:
            return True # Lock out controls & flash hazards natively
            
        # --- TASK 2 & 6: PRIORITY SYSTEM & DECAY LOGIC ---
        if driver_state == "ALERT" or driver_state == "DISTRACTED":
            # Task 4: Restore normal speed continuously & smoothly
            self.velocity = min(5.0, self.velocity + 0.05)
            self.unconscious_timer_start = None
            self.ignition_lock_start = None # Cancel Emergency Brake if Driver Recovers Visually!
            self.unc_stage = 0
            self.car_stopped = False
            
        elif driver_state == "DROWSY":
            self.velocity = 3.0
            should_hazard = True
            self.unconscious_timer_start = None
            
        elif driver_state == "UNCONSCIOUS":
            should_hazard = True
            if self.unconscious_timer_start is None:
                self.unconscious_timer_start = current_time
                self.unc_stage = 1
                
            elapsed = current_time - self.unconscious_timer_start
            
            # --- TASK 1 & 2 & 3: IMMEDIATE PROGRESSIVE BRAKING ---
            if elapsed < 15.0:
                self.unc_stage = 1
                self.velocity = max(2.5, self.velocity - 0.01) # Gentle Stage 1 (0-15s)
            elif elapsed < 25.0:
                self.unc_stage = 2
                self.velocity = max(1.0, self.velocity - 0.03) # Moderate Stage 2 (15-25s)
            elif elapsed < 30.0:
                self.unc_stage = 3
                self.velocity = max(0.2, self.velocity - 0.10) # Heavy Braking Stage 3 (25-30s)
            else:
                self.unc_stage = 4
                
        elif driver_state == "EMERGENCY":
            should_hazard = True
            self.velocity = 0.0
            if getattr(self, "ignition_lock_start", None) is None:
                self.ignition_lock_start = current_time 
            self.unconscious_timer_start = None 
                
        # Active physical deceleration smoke bounding natively into physics mappings
        if (driver_state == "UNCONSCIOUS" or driver_state == "EMERGENCY") and self.velocity < 4.8 and random.random() > 0.4:
            self.particles.append({"x": self.car_x + self.car_w//2 + random.randint(-15, 15), "y": self.car_y + self.car_h, "r": 5, "alpha": 200})
            
        self.lane_y_offset += self.velocity
        if self.lane_y_offset > 100:
            self.lane_y_offset = 0
            
        return should_hazard

    def render(self, driver_state, should_hazard, drowsy_count):
        self.screen.fill((30, 30, 30)) 
        
        for y in range(-100, self.height, 100):
            pygame.draw.rect(self.screen, (255, 255, 255), (self.width//2 - 5, y + self.lane_y_offset, 10, 50))
            pygame.draw.rect(self.screen, (200, 200, 20), (20, y + self.lane_y_offset, 5, 80))
            pygame.draw.rect(self.screen, (200, 200, 20), (self.width - 25, y + self.lane_y_offset, 5, 80))
            
        # Draw dynamic Smoke Particle Mappings natively utilizing SRCALPHA overlays bounds gracefully scaling physically
        for p in self.particles[:]:
            s = pygame.Surface((int(p["r"]*2), int(p["r"]*2)), pygame.SRCALPHA)
            pygame.draw.circle(s, (150, 150, 150, max(0, int(p["alpha"]))), (int(p["r"]), int(p["r"])), int(p["r"]))
            self.screen.blit(s, (p["x"] - p["r"], p["y"] - p["r"]))
            p["r"] += 0.8  
            p["alpha"] -= 4 
            p["y"] += self.velocity
            if p["alpha"] <= 0:
                self.particles.remove(p)
                
        car_color = (0, 150, 255) 
        if should_hazard and self.hazard_blink:
            car_color = (255, 200, 0) 
            
        pygame.draw.rect(self.screen, car_color, (self.car_x, self.car_y, self.car_w, self.car_h), border_radius=8)
        pygame.draw.rect(self.screen, (10, 10, 10), (self.car_x + 8, self.car_y + 20, self.car_w - 16, 25), border_radius=4)
        
        # --- TASK 7: UI OVERLAY ---
        state_color = (0, 255, 0)
        if driver_state == "DROWSY" or driver_state == "DISTRACTED":
            state_color = (255, 200, 0)
        elif driver_state == "UNCONSCIOUS":
            state_color = (255, 50, 50)
        elif driver_state == "EMERGENCY":
            state_color = (255, 0, 255)
            
        # HUD Canvas
        pygame.draw.rect(self.screen, (15, 15, 15), (0, 0, self.width, 110))
        pygame.draw.line(self.screen, (100, 100, 100), (0, 110), (self.width, 110), 2)
        
        kmh = int(self.velocity * 12) 
        state_txt = self.font_large.render(f"STATE: {driver_state}", True, state_color)
        spd_txt = self.font_small.render(f"Speed: {kmh} km/h", True, (200, 200, 200))
        drowsy_col = (255, 200, 0) if drowsy_count >= 3 else (200, 200, 200)
        dsw_txt = self.font_small.render(f"Drowsy Events: {drowsy_count}/3", True, drowsy_col)
        
        self.screen.blit(state_txt, (15, 15))
        self.screen.blit(spd_txt, (15, 55))
        self.screen.blit(dsw_txt, (15, 80))
        
        if self.ignition_lock_start is not None:
            ig_rem = 30.0 - (time.time() - self.ignition_lock_start)
            ig_txt = self.font_small.render(f"IGNITION: LOCKED ({ig_rem:.1f}s)", True, (255, 50, 50))
            self.screen.blit(ig_txt, (self.width - 230, 80))
        else:
            ig_txt = self.font_small.render(f"IGNITION: ACTIVE", True, (50, 255, 50))
            self.screen.blit(ig_txt, (self.width - 180, 80))
        
        if driver_state == "UNCONSCIOUS" and self.unconscious_timer_start is not None:
            elapsed = time.time() - self.unconscious_timer_start
            timer_txt = self.font_small.render(f"Unresponsive: {elapsed:.1f}s / 15.0s", True, (255, 50, 50))
            self.screen.blit(timer_txt, (self.width - 230, 55))
            
        # Absolute Emergency Layout Overlay (Ignition State Overrides Render)
        if self.ignition_lock_start is not None:
            alert_overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            alert_overlay.fill((255, 0, 0, 100)) 
            pygame.draw.rect(alert_overlay, (0, 0, 0, 200), (0, self.height//2 - 60, self.width, 120))
            self.screen.blit(alert_overlay, (0, 0))
            
            w1 = self.font_large.render("DRIVER UNRESPONSIVE", True, (255, 50, 50))
            w2 = self.font_large.render("IGNITION LOCKED", True, (255, 50, 50))
            w3 = self.font_small.render("VEHICLE SECURED", True, (255, 255, 255))
            
            self.screen.blit(w1, (self.width//2 - w1.get_width()//2, self.height//2 - 40))
            self.screen.blit(w2, (self.width//2 - w2.get_width()//2, self.height//2 - 10))
            self.screen.blit(w3, (self.width//2 - w3.get_width()//2, self.height//2 + 25))
            
        elif driver_state == "UNCONSCIOUS" and self.unc_stage > 0:
            stage_txt = self.font_large.render(f"[ EMERGENCY BRAKING: STAGE {self.unc_stage} ]", True, (255, 255, 0))
            self.screen.blit(stage_txt, (self.width//2 - stage_txt.get_width()//2, self.height//2 - 40))
            
        pygame.display.flip()
        self.clock.tick(60)
