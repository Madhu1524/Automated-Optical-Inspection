import os
import cv2
import pygame
import sys
import serial
import time
import openpyxl
import numpy as np
from threading import Thread, Event

os.environ["SDL_FBDEV"] = "/dev/fb0"
os.environ["SDL_NOMOUSE"] = "0"

for driver in ["kmsdrm", "fbcon", "directfb", "x11", "dummy"]:
    os.environ["SDL_VIDEODRIVER"] = driver
    try:
        pygame.display.init()
        print(f"[INFO] Using SDL driver: {driver}")
        break
    except pygame.error:
        continue

LOGIC_W, LOGIC_H = 900, 500
SERIAL_PORT      = "/dev/ttyUSB0"
BAUD_RATE        = 115200
EXCEL_PATH       = "/root/Bms_top.xlsx"
AOI_FOLDER       = "/root/AOI-detected-components"
LOGO_PATH        = "/root/elektronika-logo-dark 1.png"
SLIDE_INTERVAL   = 3.0

# Left Panel – Camera (shifted down to make room for logo)
CAM_W, CAM_H = 320, 220
CAM_X, CAM_Y = 10, 90      # <<< CAM_Y=90 leaves space for logo above

# Logo sits top-left above camera
LOGO_X = 10
LOGO_Y = 5
LOGO_W = 340               # same width as camera area
LOGO_H = 58

# Right Panel – AOI Image Viewer
IMG_W, IMG_H = 450, 220
IMG_X, IMG_Y = 390, 255

loop_flag      = False
excel_loaded   = False
aoi_running    = False
pause_event    = Event()
pause_event.set()
ser            = None
sheet          = None
workbook       = None
current_coords = [0, 0]
status_msg     = "System Ready"
worker_thread  = None

aoi_images      = []
aoi_index       = 0
last_slide_time = 0.0

def load_aoi_images():
    global aoi_images, aoi_index
    aoi_images = []
    if not os.path.isdir(AOI_FOLDER):
        print(f"[WARN] Folder not found: {AOI_FOLDER}")
        return
    exts  = (".png", ".jpg", ".jpeg", ".bmp")
    files = sorted([f for f in os.listdir(AOI_FOLDER) if f.lower().endswith(exts)])
    for fname in files:
        try:
            img = cv2.imread(os.path.join(AOI_FOLDER, fname))
            if img is None:
                continue
            img  = cv2.resize(img, (IMG_W, IMG_H))
            img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
            aoi_images.append((fname, surf))
        except Exception as e:
            print(f"[WARN] Failed to load {fname}: {e}")
    aoi_index = 0
    print(f"[INFO] Loaded {len(aoi_images)} AOI images")

def load_excel_file():
    global sheet, workbook, excel_loaded
    try:
        workbook     = openpyxl.load_workbook(EXCEL_PATH)
        sheet        = workbook.active
        excel_loaded = True
        update_status("Excel Loaded")
        load_aoi_images()
    except Exception as e:
        update_status(f"Excel Error: {e}")
        excel_loaded = False

def init_serial():
    global ser
    if not os.path.exists(SERIAL_PORT):
        update_status("Serial Not Found")
        return False
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        # FIX 1: Removed time.sleep(2) — it was blocking the worker thread
        # and starving draw_ui() causing camera to freeze on Start.
        # The Serial port is ready immediately after construction for most devices.
        ser.write(b"G92 X0 Y0\n")
        update_status("Serial Connected")
        return True
    except Exception as e:
        update_status(f"Serial Error: {e}")
        return False

def send_gcode(cmd):
    if ser and ser.is_open:
        ser.write((cmd + "\n").encode())

def home():
    global aoi_running
    aoi_running = False
    send_gcode("G90 X0 Y0")
    update_coordinates(0, 0)
    update_status("Homed")

def move_bot(x, y):
    send_gcode(f"G0 X{x} Y{y}")
    update_coordinates(x, y)

def get_row_data(row):
    try:
        return sheet.cell(row=row, column=2).value, sheet.cell(row=row, column=3).value
    except:
        return None, None

def update_status(msg):
    global status_msg
    status_msg = msg

def update_coordinates(x, y):
    global current_coords
    current_coords = [x, y]

def stop():
    global loop_flag, aoi_running
    loop_flag   = False
    aoi_running = False
    pause_event.set()
    update_status("STOPPED")

def toggle_pause():
    if pause_event.is_set():
        pause_event.clear()
        update_status("PAUSED")
    else:
        pause_event.set()
        update_status("RESUMED")

def worker():
    global loop_flag, aoi_running
    if not init_serial():
        return
    if not sheet:
        update_status("Load Excel First")
        return
    loop_flag   = True
    aoi_running = True
    update_status("RUNNING")
    row = 1
    while loop_flag and row <= sheet.max_row:
        pause_event.wait()
        x, y = get_row_data(row)
        if x is not None and y is not None:
            move_bot(x, y)
            time.sleep(1)
        row += 1
    home()
    update_status("DONE")
    if ser:
        ser.close()

def start_worker():
    global worker_thread
    if worker_thread and worker_thread.is_alive():
        update_status("Already Running")
        return
    worker_thread = Thread(target=worker, daemon=True)
    worker_thread.start()

# ==== PYGAME INIT ====
pygame.init()
info   = pygame.display.Info()
PHYS_W = info.current_w
PHYS_H = info.current_h
print(f"[INFO] Hardware Resolution: {PHYS_W}x{PHYS_H}")

screen = pygame.display.set_mode((PHYS_W, PHYS_H), pygame.FULLSCREEN | pygame.DOUBLEBUF)
canvas = pygame.Surface((LOGIC_W, LOGIC_H))

font_big   = pygame.font.SysFont("Arial", 22, bold=True)
font_med   = pygame.font.SysFont("Arial", 18)
font_small = pygame.font.SysFont("Arial", 13)
clock      = pygame.time.Clock()

BG     = (15,  15,  20)
BORDER = (80,  80, 100)
CYAN   = (0,  220, 220)
GREEN  = (50, 200,  50)
WHITE  = (255, 255, 255)
YELLOW = (240, 200,  50)

# ==== LOAD LOGO — top-left position ====
logo_surface = None

def load_logo():
    global logo_surface
    if not os.path.exists(LOGO_PATH):
        print(f"[WARN] Logo not found: {LOGO_PATH}")
        return
    try:
        raw = pygame.image.load(LOGO_PATH)
        try:
            raw = raw.convert_alpha()
        except Exception:
            raw = raw.convert()
        lw, lh  = raw.get_size()
        max_w   = LOGO_W - 10
        max_h   = LOGO_H - 8
        scale   = min(max_w / lw, max_h / lh)
        new_w   = int(lw * scale)
        new_h   = int(lh * scale)
        logo_surface = pygame.transform.smoothscale(raw, (new_w, new_h))
        print(f"[INFO] Logo scaled to: {new_w}x{new_h}")
    except Exception as e:
        print(f"[WARN] Logo load failed: {e}")

load_logo()

# ==== BUTTONS (right side, unchanged x positions) ====
BW, BH = 215, 36
bx1 = 390
bx2 = 390 + BW + 10

buttons = [
    {"label": "▶  Start",         "rect": pygame.Rect(bx1,  20, BW, BH), "action": start_worker,    "color": (40, 140,  40)},
    {"label": "⏸  Pause/Resume",  "rect": pygame.Rect(bx2,  20, BW, BH), "action": toggle_pause,    "color": (160,120,  30)},
    {"label": "⌂  Home",          "rect": pygame.Rect(bx1,  63, BW, BH), "action": home,            "color": (40,  80, 160)},
    {"label": "■  Stop",          "rect": pygame.Rect(bx2,  63, BW, BH), "action": stop,            "color": (160, 40,  40)},
    {"label": "📂  Load Excel",   "rect": pygame.Rect(bx1, 106, BW, BH), "action": load_excel_file, "color": (70,  70, 160)},
    {"label": "🔄  Reload Images","rect": pygame.Rect(bx2, 106, BW, BH), "action": load_aoi_images, "color": (40, 130, 130)},
    # Quit removed — press ESC to exit
]

# FIX 2: Open camera and set buffer size to 1 so only the latest frame
# is kept — prevents reading stale frames that cause visible lag.
cap = cv2.VideoCapture(0)
if cap.isOpened():
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # <<< FIX 2: keep only latest frame
    print("[INFO] Camera opened, buffer size set to 1")
else:
    print("[WARN] Camera not available")
    cap = None

load_aoi_images()

# ==== DRAW UI ====
def draw_ui():
    global aoi_index, last_slide_time
    canvas.fill(BG)

    # ── TOP-LEFT: Logo banner above camera ─────────────────────
    pygame.draw.rect(canvas, (8, 18, 36),
                     (LOGO_X, LOGO_Y, LOGO_W, LOGO_H),
                     border_radius=7)
    pygame.draw.rect(canvas, (25, 55, 110),
                     (LOGO_X, LOGO_Y, LOGO_W, LOGO_H),
                     1, border_radius=7)

    if logo_surface:
        lx = LOGO_X + (LOGO_W - logo_surface.get_width())  // 2
        ly = LOGO_Y + (LOGO_H - logo_surface.get_height()) // 2
        canvas.blit(logo_surface, (lx, ly))
    else:
        fb = font_med.render("ELEKTRONIKA", True, (40, 100, 200))
        canvas.blit(fb, (LOGO_X + 8,
                         LOGO_Y + (LOGO_H - fb.get_height()) // 2))

    # ── LEFT: Camera Feed label + box ──────────────────────────
    canvas.blit(font_med.render("Camera Feed", True, CYAN), (CAM_X, LOGO_Y + LOGO_H + 4))
    pygame.draw.rect(canvas, BORDER, (CAM_X-2, CAM_Y-2, CAM_W+4, CAM_H+4), 2)

    if cap and cap.isOpened():
        # FIX 3: Drain any stale buffered frames by calling grab() before
        # read() — grab() discards a frame without decoding it (very fast).
        # This ensures we always display the most recent camera frame.
        cap.grab()
        cap.grab()
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (CAM_W, CAM_H))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            surf  = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            canvas.blit(surf, (CAM_X, CAM_Y))
    else:
        pygame.draw.rect(canvas, (25, 25, 35), (CAM_X, CAM_Y, CAM_W, CAM_H))
        no_cam = font_med.render("No Camera", True, (90, 90, 90))
        canvas.blit(no_cam, (CAM_X + 90, CAM_Y + 95))

    canvas.blit(font_med.render(f"Status : {status_msg}", True, GREEN),
                (CAM_X, CAM_Y + CAM_H + 10))
    canvas.blit(font_med.render(f"X : {current_coords[0]}   Y : {current_coords[1]}", True, YELLOW),
                (CAM_X, CAM_Y + CAM_H + 34))

    # ── RIGHT TOP: Panel title (no logo here anymore) ──────────
    canvas.blit(font_big.render("AOI CONTROL PANEL", True, WHITE), (bx1, -2))

    # ── RIGHT: Buttons ─────────────────────────────────────────
    for btn in buttons:
        pygame.draw.rect(canvas, btn["color"], btn["rect"], border_radius=7)
        pygame.draw.rect(canvas, BORDER,       btn["rect"], 1, border_radius=7)
        lbl = font_med.render(btn["label"], True, WHITE)
        tx  = btn["rect"].x + (btn["rect"].width  - lbl.get_width())  // 2
        ty  = btn["rect"].y + (btn["rect"].height - lbl.get_height()) // 2
        canvas.blit(lbl, (tx, ty))

    # ── RIGHT BOTTOM: AOI Image Viewer ─────────────────────────
    canvas.blit(font_med.render("AOI Detected Components", True, CYAN),
                (IMG_X, IMG_Y - 26))
    pygame.draw.rect(canvas, BORDER, (IMG_X-2, IMG_Y-2, IMG_W+4, IMG_H+4), 2)

    if aoi_running and aoi_images:
        now = time.time()
        if now - last_slide_time >= SLIDE_INTERVAL:
            aoi_index       = (aoi_index + 1) % len(aoi_images)
            last_slide_time = now
        fname, surf = aoi_images[aoi_index]
        canvas.blit(surf, (IMG_X, IMG_Y))
    else:
        pygame.draw.rect(canvas, (22, 22, 32), (IMG_X, IMG_Y, IMG_W, IMG_H))
        msg = "Press Start to view AOI images" if not aoi_running else "No images in AOI folder"
        txt = font_med.render(msg, True, (80, 80, 80))
        canvas.blit(txt, (IMG_X + (IMG_W - txt.get_width()) // 2,
                          IMG_Y + IMG_H // 2 - 10))

    scaled = pygame.transform.scale(canvas, (PHYS_W, PHYS_H))
    screen.blit(scaled, (0, 0))
    pygame.display.flip()

# ==== MAIN LOOP ====
try:
    while True:
        draw_ui()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                stop(); pygame.quit(); sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    stop(); pygame.quit(); sys.exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my  = event.pos
                logic_x = mx * (LOGIC_W / PHYS_W)
                logic_y = my * (LOGIC_H / PHYS_H)
                for btn in buttons:
                    if btn["rect"].collidepoint((logic_x, logic_y)):
                        btn["action"]()
        clock.tick(30)
finally:
    stop()
    if cap: cap.release()
    if ser and ser.is_open: ser.close()