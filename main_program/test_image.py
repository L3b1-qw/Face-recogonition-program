import cv2
import numpy as np
import config
from ultralytics import YOLO
from main_program import Detection  # นำเข้า class จาก main program


class TestImage:
    
    def __init__(self):
        # ใช้ Detection class จาก main program
        self.detector = Detection()
        
        # โหลดโมเดล yolo
        self.yolo_model = YOLO(config.YOLO_MODEL_PATH)

        # กำหนด threshold 
        self.threshold = config.RECOGNITION_THRESHOLD
        

    def test_single_image(self, image_path):
        # โหลดรูป
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Failed to load image: {image_path}")
            return
        
        # วาดเส้น detection line
        cv2.line(frame, config.LINE_START_POINT, config.LINE_END_POINT, 
                config.LINE_COLOR, thickness=2)
        

        results = self.yolo_model(
            frame, 
            iou=config.YOLO_IOU_THRESHOLD, 
            conf=config.YOLO_CONF_THRESHOLD, 
            device=config.YOLO_DEVICE
        )

        # ประมวลผลแต่ละใบหน้าที่เจอ
        for result in results:
            if result.boxes:
                for box in result.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = map(int, box)

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # ขยาย bbox
                    ex1, ey1, ex2, ey2 = self.detector.expand_bbox(
                        x1, y1, x2, y2, config.BBOX_EXPAND_RATIO
                    )

                    # check อยู๋ฝั่งซ้ายของเส้นมั้ย
                    if self.detector.is_left_of_line(
                        (center_x, center_y), 
                        config.LINE_START_POINT, 
                        config.LINE_END_POINT
                    ):
                        
                        # วาด bbox
                        cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), 
                                    config.BBOX_COLOR_DETECTED, config.BBOX_THICKNESS)
                        
                        # crop face
                        cropped_face = frame[ey1:ey2, ex1:ex2]
                        cv2.imshow('Original Face', cropped_face)


                        # ================== IMAGE PROCESSING ==================
                        norm1 = self.detector.illumination(cropped_face)
                        enhance_img = self.detector.enhance_image(norm1)
                        norm2 = self.detector.normalize(enhance_img)

                        cv2.imshow('Processed Face', norm2)
                        
                        # embed รูป
                        embedding = self.detector.get_face_embedding(norm2)

                        if embedding is not None:
                            # query ใน db
                            db_name, similarity = self.detector.recognize_face(embedding)
                            
                            # cosine > threshold หรือไม่
                            if similarity >= self.threshold:
                                final_name = db_name
                                text_color = config.TEXT_COLOR_KNOWN
                                print(f"Match: {db_name} (similarity: {similarity:.3f} >= {self.threshold})")
                            else:
                                final_name = "Unknown"
                                text_color = config.TEXT_COLOR_UNKNOWN
                                print(f"Rejected: {db_name} (similarity: {similarity:.3f} < {self.threshold})")
                            
                            # แสดงผลบนรูป
                            display_text = f"{final_name} ({similarity:.2f})"
                            cv2.putText(frame, display_text, (x1, y1 - 30),
                                      config.FONT_TYPE, config.FONT_SCALE, 
                                      text_color, config.FONT_THICKNESS)



        cv2.imshow("Face Recognition Test", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        self.detector.close()


if __name__ == "__main__":
    tester = TestImage()
    
    try:
        # กำหนด path image
        img_path = r"image_cap\image_test\Screenshot (715).png"
        print(f"Testing image: {img_path}")
        tester.test_single_image(img_path)
        
    except KeyboardInterrupt:
        print("Stopped testing")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if hasattr(tester, 'detector'):
            tester.detector.close()