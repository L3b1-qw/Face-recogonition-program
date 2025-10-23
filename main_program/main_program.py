import cv2
import requests
import numpy as np
import time
import psycopg2
import os
import datetime
from mtcnn import MTCNN
from ultralytics import YOLO
from keras_facenet import FaceNet
from PIL import Image, ImageEnhance
import config

class Detection:

    def __init__(self): 
        # กำหนดโมเดล facenet กับ mtcnn
        self.facenet = FaceNet()
        self.detector = MTCNN()
        
        
        self.yolo_model = config.YOLO_MODEL_PATH
        self.cctv_url = config.CCTV_URL
        self.RECOGNITION_THRESHOLD = config.RECOGNITION_THRESHOLD
        self.delay_snap = config.DELAY_SNAP
        self.recog_delay = config.RECOG_DELAY
        
        # config เส้น
        self.startpoint = config.LINE_START_POINT
        self.endpoint = config.LINE_END_POINT
        self.line_color = config.LINE_COLOR
        
        # ขยาย bbox
        self.expand = config.BBOX_EXPAND_RATIO
        
        # db config
        self.db_config = config.DB_CONFIG
        self.conn = None
        self.cur = None
        
        # path save
        self.save_image_path = config.SAVE_IMAGE_PATH
        self.enhance_path = config.ENHANCE_PATH
        self.unknown_path = config.UNKNOWN_PATH
        
        self.last_recog = {}

        # สร้างโฟลเดอร์ save_image_path, enhance_path , unknown_path
        os.makedirs(self.save_image_path, exist_ok=True)
        os.makedirs(self.enhance_path, exist_ok=True)
        os.makedirs(self.unknown_path, exist_ok=True)
        
        # เชื่อม db
        self.connect_database()

    # function เชื่อมdb
    def connect_database(self):
        try:
            self.conn = psycopg2.connect(**self.db_config)
            self.cur = self.conn.cursor()
            print("Database connected successfully.")
        except Exception as e:
            print(f"Database connection failed: {e}")
            self.conn = None
            self.cur = None

    def close(self):
        if self.conn:
            self.conn.close()
            print("Database connection closed.")

    # func ดึงรูปจากหัวกล้อง
    def get_snapshot(self):
        try:
            response = requests.get(self.cctv_url, timeout=5)
            response.raise_for_status()  
            img_np = np.frombuffer(response.content, np.uint8)
            frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            return frame
        except requests.exceptions.RequestException as e:
            print(f"Error fetching snapshot: {e}")
            return None
        
    # func crop face
    def get_face_crop(self, image):
        faces = []
        results = self.detector.detect_faces(image)

        if not results:
            print("no face detect.")
            return faces
        else:
            print("detect face")

        for result in results:
            x, y, width, height = result['box']  
            x, y = max(0, x), max(0, y) 
            x2 = x + width
            y2 = y + height

            h, w = image.shape[:2]
            x2 = min(x2, w)
            y2 = min(y2, h)

            cropped_face = image[y:y2, x:x2]
            faces.append(cropped_face)
        return faces
    
    # ============== image processing =====================
    # func กำจัดเงารูป
    def illumination(self, img):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        gamma = config.GAMMA_CORRECTION
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_corrected = cv2.LUT(gray, table)

        hist_equalized = cv2.equalizeHist(gamma_corrected)
        return hist_equalized
    
    # func normalize รูป
    def normalize(self, img, target_mean=None):
        if target_mean is None:
            target_mean = config.TARGET_MEAN_NORMALIZATION
            
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        current_mean = np.mean(gray)

        if current_mean > 0:
            adj = target_mean / current_mean
            adj = np.clip(adj, 0.5, 2)

            norm = img * adj
            norm = np.clip(norm, 0, 255).astype('uint8')
            return norm

        return img

    
    def enhance_image(self, img_np):
        # upcaling รูป
        upscale_factor = config.UPSCALE_FACTOR

        height, width = img_np.shape[:2]
        upscaled_img_np = cv2.resize(
            img_np, 
            (width * upscale_factor, height * upscale_factor), 
            interpolation=cv2.INTER_CUBIC
        )

        # แปลงเป็น array เพื่อใช้ imgpil
        img_pil = Image.fromarray(cv2.cvtColor(upscaled_img_np, cv2.COLOR_BGR2RGB))

        # ปรับ contrast
        enhancer_contrast = ImageEnhance.Contrast(img_pil)
        img_pil = enhancer_contrast.enhance(config.CONTRAST_ENHANCE_FACTOR)
        
        final_img_np = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        return final_img_np
    
    #=======================================================================

    # func แปลง face crop เป็นเวกเตอร์
    def get_face_embedding(self, face_image):
        # เช็คมีรูปหรือไม่
        if face_image.size == 0:
            return None
        
        # resize รูปภาพ 160*160 
        face_resize = cv2.resize(face_image, config.FACENET_INPUT_SIZE)
        face_input = np.expand_dims(face_resize, axis=0)
        emb = self.facenet.embeddings(face_input)[0]
        norm = np.linalg.norm(emb)
        if np.ndim(norm) > 0:
            norm = norm.item()
        emb = emb / norm
        return emb

    # func query embedding ใน db
    def recognize_face(self, query_embedding):
        if self.cur is None:
            print("Database connection not available.")
            return "Unknown", 0.0

        try:
            embedding_str = "[" + ",".join(str(x) for x in query_embedding.flatten()) + "]"
            
            # query ใน db
            self.cur.execute("""
                SELECT e.name, (1 - (em.embedding <=> %s::vector)) AS similarity
                FROM vgg_emb em
                JOIN vgg_emp e ON em.employee_id = e.id
                ORDER BY similarity DESC
                LIMIT 1
            """, (embedding_str,))
            
            # result เก็บชื่อกับค่า cosine
            result = self.cur.fetchone()
            
            # เช็ค cosine > threshold หรือไม่
            if result:
                db_name, similarity = result
                if similarity >= self.RECOGNITION_THRESHOLD:
                    print(f"Match found: {db_name} (similarity: {similarity:.3f})")
                    return db_name, similarity
                else:
                    print(f"No strong match found (top similarity: {similarity:.3f})")
                    return "Unknown", similarity
            
            return "Unknown", 0.0
            
        except Exception as e:
            print(f"Face recognition error: {e}")
            if self.conn:
                self.conn.rollback()
            return "Unknown", 0.0
        
    # func ขยาย bbox
    def expand_bbox(self, x1, y1, x2, y2, expand):
        width = x2 - x1
        height = y2 - y1

        # คำนวณ center ของ bbox
        cx = x1 + width / 2
        cy = y1 + height / 2

        # ขยาย bbox
        new_width = width * (1 + expand)
        new_height = height * (1 + expand)

        # คำนวณมุม bbox ใหม่
        ex1 = int(cx - new_width / 2)
        ey1 = int(cy - new_height / 2)
        ex2 = int(cx + new_width / 2)
        ey2 = int(cy + new_height / 2)

        return ex1, ey1, ex2, ey2

    # insert log table
    def insert_log(self, name, confidence, image_path):
        if self.cur is None:
            print("Database connection not available.")
            return

        try:
            self.cur.execute(
                """
                INSERT INTO face_log (name, confidences, image)
                VALUES (%s, %s, %s)
                """, (name, confidence, image_path)
            )
            self.conn.commit()
            print(f"Log inserted for {name} with confidence {confidence:.2f}.")
        except Exception as e:
            print(f"Failed to insert log: {e}")
            if self.conn:
                self.conn.rollback()

    # func เช็ค bbox ข้ามเส้นฝั่งซ้าย
    def is_left_of_line(self, center, line_start, line_end):
        px, py = center
        x1, y1 = line_start
        x2, y2 = line_end
        
        # Calculate the 2D cross product to determine the side of the line
        cross_product = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        
        # A negative cross product means the point is to the left
        # of the vector (x1,y1)->(x2,y2)
        return cross_product > 0

    def main(self):
        """The main loop for capturing, identifying, and logging."""
        yolo_model = YOLO(self.yolo_model)
        
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.WINDOW_NAME, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

        while True:
            frame = self.get_snapshot()
            if frame is None:
                time.sleep(self.delay_snap)
                continue

            cv2.line(frame, self.startpoint, self.endpoint, self.line_color, thickness=2)
            
            # config yolo 
            results = yolo_model.track(
                frame, 
                tracker=config.BOTSORT_TRACKER_PATH, 
                persist=True,
                conf=config.YOLO_CONF_THRESHOLD,
                iou=config.YOLO_IOU_THRESHOLD,
                max_det=config.YOLO_MAX_DETECTIONS,
                device=config.YOLO_DEVICE
            )

            for result in results:
                if result.boxes:
                    for box in result.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, box)

                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2

                        ex1, ey1, ex2, ey2 = self.expand_bbox(x1, y1, x2, y2, self.expand)

                        if self.is_left_of_line((center_x, center_y), self.startpoint, self.endpoint):
                            cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), config.BBOX_COLOR_DETECTED, config.BBOX_THICKNESS)
                            
                            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            faces = self.get_face_crop(rgb_image)
                            
                            for face in faces:
                                bgr_face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                                norm1 = self.illumination(bgr_face)
                                enhance_img = self.enhance_image(norm1)
                                norm2 = self.normalize(enhance_img)
                                cv2.imshow('norm_img', norm2)
                                embedding = self.get_face_embedding(norm2)

                                if embedding is not None:
                                    name, similarity = self.recognize_face(embedding)

                                    if name != "Unknown":
                                        display_id = f"{name}" 
                                        cv2.putText(
                                            frame, display_id, (x1, y1 - 10), 
                                            config.FONT_TYPE, config.FONT_SCALE, 
                                            config.TEXT_COLOR_KNOWN, config.FONT_THICKNESS
                                        )

                                        if name not in self.last_recog or (time.time() - self.last_recog[name] >= self.recog_delay):
                                            self.last_recog[name] = time.time()
                                            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                                            image_path = os.path.join(self.save_image_path, f"{name}_{timestamp}_{similarity:.2f}.jpg")
                                            cv2.imwrite(image_path, bgr_face)
                                            self.insert_log(name, similarity, image_path)
                                    else:
                                        cv2.putText(
                                            frame, "Unknown", (x1, y1 - 10), 
                                            config.FONT_TYPE, config.FONT_SCALE, 
                                            config.TEXT_COLOR_UNKNOWN, config.FONT_THICKNESS
                                        )
                                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                                        image_path = os.path.join(self.unknown_path, f"{name}_{timestamp}_{similarity:.2f}.jpg")
                                        enhance_image_path = os.path.join(self.enhance_path, f"enhance_{name}_{timestamp}_{similarity:.2f}.jpg")
                                        cv2.imwrite(image_path, bgr_face)

            cv2.imshow(config.WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            time.sleep(self.delay_snap)

        cv2.destroyAllWindows()
        self.close()

if __name__ == "__main__":
    app = Detection()
    try:
        app.main()
    except KeyboardInterrupt:
        print("Stop recognize face")
    finally:
        app.close()