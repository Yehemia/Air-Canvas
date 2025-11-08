import cv2
import numpy as np
import mediapipe as mp


mp_hands = mp.solutions.hands
# Mengatur sensitivitas deteksi dan tracking tangan
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.8)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280) # Lebar kamera
cap.set(4, 720)  # Tinggi kamera

# Kanvas utama untuk hasil gambar final
canvas = np.zeros((720, 1280, 3), np.uint8)
# Kanvas sementara khusus untuk Mode Bentuk
scratch_pad = np.zeros((720, 1280, 3), np.uint8)

# Variabel state global
x_prev, y_prev = 0, 0
fingers_prev = [0,0,0,0,0]     
alpha = 0.7                     
brush_thickness = 15
eraser_thickness = 100

# --- DEFINISI WARNA & TOMBOL ---
RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
ERASER_COLOR = (0, 0, 0)
WHITE = (255, 255, 255)
SHAPE_MODE_COLOR = (200, 200, 200)

drawing_color = RED         
last_draw_color = RED       

# Daftar tombol virtual di layar
palette_buttons = [
    {'center': (300, 70), 'radius': 40, 'color': RED, 'name': 'MERAH'},
    {'center': (420, 70), 'radius': 40, 'color': GREEN, 'name': 'HIJAU'},
    {'center': (540, 70), 'radius': 40, 'color': BLUE, 'name': 'BIRU'},
    {'center': (660, 70), 'radius': 40, 'color': YELLOW, 'name': 'KUNING'},
    {'center': (850, 70), 'radius': 40, 'color': SHAPE_MODE_COLOR, 'name': 'SHAPE', 'is_shape_mode': True},
    {'center': (1100, 70), 'radius': 40, 'color': WHITE, 'name': 'HAPUS', 'is_eraser': True}
]

# Menganalisis coretan dan mengubahnya menjadi bentuk geometris sempurna
def detect_and_draw_shape(src_img, dest_img, color):
    gray = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) > 1000:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            objCor = len(approx)
            x, y, w, h = cv2.boundingRect(approx)

            if objCor == 3:   # Segitiga
                cv2.polylines(dest_img, [approx], True, color, brush_thickness)
            elif objCor == 4: # Persegi/Persegi Panjang
                aspectRatio = float(w)/h
                if 0.95 < aspectRatio < 1.05: cv2.rectangle(dest_img, (x, y), (x+w, y+h), color, brush_thickness)
                else: cv2.rectangle(dest_img, (x, y), (x+w, y+h), color, brush_thickness)
            elif objCor > 4:  # Lingkaran
                circularity = 4 * np.pi * cv2.contourArea(cnt) / (peri * peri)
                if 0.7 < circularity < 1.2:
                     cv2.circle(dest_img, (int(x + w//2), int(y + h//2)), int(max(w, h)//2), color, brush_thickness)
                else: # Bentuk bebas 
                    cv2.drawContours(dest_img, [cnt], -1, color, brush_thickness)

# Menggambar antarmuka pengguna (tombol warna & status)
def draw_ui(img):
    # Gambar tombol palet
    for btn in palette_buttons:
        cv2.circle(img, btn['center'], btn['radius'] + 5, (50, 50, 50), cv2.FILLED)
        cv2.circle(img, btn['center'], btn['radius'], btn['color'], cv2.FILLED)
        text = btn['name'][:1]
        if 'is_eraser' in btn: text = "X"
        elif 'is_shape_mode' in btn: text = "S"
        text_color = (0,0,0) if btn['color'] in [YELLOW, SHAPE_MODE_COLOR, WHITE] else (255,255,255)
        cv2.putText(img, text, (btn['center'][0]-15, btn['center'][1]+15), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)

    # Gambar indikator status aktif
    cv2.rectangle(img, (10,10), (110,110), drawing_color, cv2.FILLED)
    cv2.rectangle(img, (10,10), (110,110), (100,100,100), 5)
    label = "SHAPE" if drawing_color == SHAPE_MODE_COLOR else "AKTIF"
    cv2.putText(img, label, (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

while True:
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1) # Efek cermin

    # Proses deteksi tangan
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    lm_list = []

    if results.multi_hand_landmarks:
        for id, lm in enumerate(results.multi_hand_landmarks[0].landmark):
            h, w, c = frame.shape
            lm_list.append([id, int(lm.x * w), int(lm.y * h)])

    if len(lm_list) != 0:
        # Dapatkan koordinat penting jari
        x1, y1 = lm_list[8][1:]       # Telunjuk
        x_pinky, y_pinky = lm_list[20][1:] # Kelingking

        # Cek status 5 jari (naik/turun)
        fingers = []
        if lm_list[4][1] > lm_list[3][1]: fingers.append(1) # Ibu Jari
        else: fingers.append(0)
        for tip in [8, 12, 16, 20]: # 4 Jari lainnya
            if lm_list[tip][2] < lm_list[tip - 2][2]: fingers.append(1)
            else: fingers.append(0)

        # Mode 1: Seleksi (Telunjuk & Tengah naik)
        if fingers[1] == 1 and fingers[2] == 1 and fingers[4] == 0:
            x_prev, y_prev = 0, 0
            # Cek sentuhan pada tombol palet
            for btn in palette_buttons:
                if np.sqrt((x1-btn['center'][0])**2 + (y1-btn['center'][1])**2) < btn['radius']:
                    if 'is_eraser' in btn: drawing_color = ERASER_COLOR
                    elif 'is_shape_mode' in btn: drawing_color = SHAPE_MODE_COLOR
                    else:
                        drawing_color = btn['color']
                        last_draw_color = btn['color']
                    break
            cv2.circle(frame, (x1, y1), 25, drawing_color if drawing_color != ERASER_COLOR else WHITE, cv2.FILLED)

        # Mode 2: Menggambar (Hanya Telunjuk naik)
        elif fingers[1] == 1 and fingers[2] == 0:
            cv2.circle(frame, (x1, y1), 15, drawing_color, cv2.FILLED)
            if x_prev == 0 and y_prev == 0: x_prev, y_prev = x1, y1
            # Menghaluskan gerakan
            x_draw, y_draw = int(x_prev*(1-alpha)+x1*alpha), int(y_prev*(1-alpha)+y1*alpha)

            # Gambar ke kanvas yang sesuai mode
            if drawing_color == SHAPE_MODE_COLOR:
                cv2.line(scratch_pad, (x_prev, y_prev), (x_draw, y_draw), last_draw_color, brush_thickness)
            else:
                cv2.line(canvas, (x_prev, y_prev), (x_draw, y_draw), drawing_color, brush_thickness)
            x_prev, y_prev = x_draw, y_draw

        # Mode 3: Menghapus (Kelingking naik)
        elif fingers[4] == 1 and fingers[1] == 0:
             cv2.circle(frame, (x_pinky, y_pinky), 30, WHITE, cv2.FILLED)
             cv2.circle(frame, (x_pinky, y_pinky), 30, ERASER_COLOR, 2)
             if x_prev == 0 and y_prev == 0: x_prev, y_prev = x_pinky, y_pinky
             x_draw, y_draw = int(x_prev*(1-alpha)+x_pinky*alpha), int(y_prev*(1-alpha)+y_pinky*alpha)
             cv2.line(canvas, (x_prev, y_prev), (x_draw, y_draw), ERASER_COLOR, eraser_thickness)
             x_prev, y_prev = x_draw, y_draw
        else:
            x_prev, y_prev = 0, 0

        # Cek jika jari diangkat saat Mode Bentuk aktif
        if fingers_prev[1] == 1 and fingers[1] == 0 and drawing_color == SHAPE_MODE_COLOR:
            detect_and_draw_shape(scratch_pad, canvas, last_draw_color)
            scratch_pad[:] = 0 # Bersihkan kanvas sementara

        fingers_prev = fingers[:]
    else:
        fingers_prev = [0,0,0,0,0]

    # --- RENDER TAMPILAN AKHIR ---
    # Gabungkan kanvas utama, kanvas sementara, dan video webcam
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, img_inv)
    frame = cv2.bitwise_or(frame, canvas)

    # Menampilkan coretan sementara
    img_gray_scratch = cv2.cvtColor(scratch_pad, cv2.COLOR_BGR2GRAY)
    _, img_inv_scratch = cv2.threshold(img_gray_scratch, 50, 255, cv2.THRESH_BINARY_INV)
    img_inv_scratch = cv2.cvtColor(img_inv_scratch, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, img_inv_scratch)
    frame = cv2.bitwise_or(frame, scratch_pad)

    draw_ui(frame) # Gambar UI di atas segalanya
    cv2.imshow("Air Canvas Pro", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()