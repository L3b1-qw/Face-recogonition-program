import os
from dotenv import load_dotenv

load_dotenv()

# ==================== MAIN PROGRAM CONFIG ====================

# กำหนดโมเดล path
YOLO_MODEL_PATH = 'main_program/model/yolov11s-face.pt'
BOTSORT_TRACKER_PATH = 'main_program/model/botsort.yaml'

# กำหนด url กล้อง delay ส่งเฟรมต่อวิ
CCTV_URL = 'http://KPanboonlue:kerry%40123@172.25.141.212/snapshot.cgi'
DELAY_SNAP = 0.5  

# ปรับค่า threshold
RECOGNITION_THRESHOLD = 0.70  
RECOG_DELAY = 3  

# กำหนดเส้น
LINE_START_POINT = (600, 0) # จุดเริ่มเส้น
LINE_END_POINT = (3500, 2000) # จุดจบเส้น
LINE_COLOR = (0, 255, 0)  # BGR อันนี้ตั้งสีเขียว

# ปรับขนาดขยาย bounding box
BBOX_EXPAND_RATIO = 0.4  # ขยาย 40 %

# yolo config
YOLO_CONF_THRESHOLD = 0.5  # confidence yolo
YOLO_IOU_THRESHOLD = 0.5  # iou
YOLO_MAX_DETECTIONS = 10  # จำนวนที่ต้องการให้ yolo detect
YOLO_DEVICE = 'cuda:0'  # กำหนดให้ใช้การ์ดจอ ('cpu' สำหรับcpu)

# image process
FACENET_INPUT_SIZE = (160, 160)  # ปรับขนาดรูป 160*160 ก่อน emb
UPSCALE_FACTOR = 2  # กำหนดการ upscaling
CONTRAST_ENHANCE_FACTOR = 1.2  # ปรับ contrast
GAMMA_CORRECTION = 0.8  # ปรับ gamma
TARGET_MEAN_NORMALIZATION = 127  # ปรับค่าเฉลี่ย norm

# database config
DB_CONFIG = {
    "host": os.getenv('HOST'),
    "port": os.getenv('PORT'),
    "dbname": os.getenv('DBNAME'),
    "user": os.getenv('USER'),
    "password": os.getenv('PASSWORD'),
}

# path save รูป
SAVE_IMAGE_PATH = 'image_cap/employee'
ENHANCE_PATH = 'image_cap/enhance'
UNKNOWN_PATH = 'image_cap/unknown'

# ขนาดหน้าต่าง
WINDOW_NAME = 'Face Recognition'
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600

# ปรับฟ้อนต์
FONT_TYPE = 2  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
TEXT_COLOR_KNOWN = (0, 255, 0)  # สีเขียวเมื่อเจอพนักงาน
TEXT_COLOR_UNKNOWN = (0, 0, 255)  # แดงเมื่อไม่เจอ
BBOX_COLOR_DETECTED = (0, 255, 0)  # bounding box เขียวเป็นพนักงาน
BBOX_THICKNESS = 2 # ความหนาเส้น bounding box

# ==================== REGISTER PROGRAM CONFIG ====================
# โมเดลสำหรับ insert image
INSERT_YOLO_MODEL = 'model/yolov11s-face.pt'
INSERT_FACENET_SIZE = (160, 160)  # ขนาดรูปสำหรับ FaceNet

# การ augment รูป
NUM_AUGMENTATIONS = 9  # จำนวนรูปที่จะ augment จากรูปต้นฉบับ 1 รูป
AUG_BRIGHTNESS_CONTRAST_PROB = 0.6  # โอกาสการปรับ brightness/contrast
AUG_COMPRESSION_QUALITY_LOW = 80  # คุณภาพต่ำสุดของ compression
AUG_COMPRESSION_QUALITY_HIGH = 100  # คุณภาพสูงสุดของ compression
AUG_SHIFT_LIMIT = 0.08  # ขีดจำกัดการเลื่อนรูป
AUG_SCALE_LIMIT = 0.2  # ขีดจำกัดการซูมรูป
AUG_ROTATE_LIMIT = 10  # องศาสูงสุดที่จะหมุนรูป
AUG_SHIFT_SCALE_ROTATE_PROB = 0.5  # โอกาสการ shift/scale/rotate
AUG_HORIZONTAL_FLIP_PROB = 0.4  # โอกาสการ flip ซ้าย-ขวา

# directories สำหรับ insert image
BASE_SAVE_DIR = 'saved_images'  # โฟลเดอร์หลักสำหรับเก็บรูป
EMBEDDING_DIR = 'embedding_files'  # โฟลเดอร์เก็บ embedding files
EMBEDDING_FILENAME = 'test.npz'  # ชื่อไฟล์ embedding

# การแสดงผลรูป
DISPLAY_COLS = 3  # จำนวนคอลัมน์ในการแสดงรูป
FIGURE_SIZE_WIDTH = 15  # ความกว้างของ figure
FIGURE_SIZE_HEIGHT_PER_ROW = 5  # ความสูงต่อแถว

# Parallel processing
MAX_WORKERS = 4  # จำนวน workers สำหรับ parallel processing