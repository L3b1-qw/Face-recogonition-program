import psycopg2
import numpy as np
import os
import time
import mtcnn
import cv2
import shutil
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import albumentations as A
import math
from ultralytics import YOLO
from tkinter import Tk, filedialog
from tkinter.filedialog import askopenfilenames
from PIL import Image
from matplotlib import pyplot
from keras_facenet import FaceNet
from concurrent.futures import ProcessPoolExecutor
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector
import config


class INSERTIMAGE:
    
    def __init__(self, directory=None):
        # โหลดโมเดล 
        self.embed = FaceNet()
        self.detector = mtcnn.MTCNN()
        
        # กำหนด path
        self.directory = directory if directory else config.BASE_SAVE_DIR
        self.target_size = config.INSERT_FACENET_SIZE
        
        # สร้าง array สำหรับเก็บข้อมูล
        self.X = []  # เก็บรูปภาพ
        self.Y = []  # เก็บusername
        self.user = []  # เก็บข้อมูลผู้ใช้ทั้งหมด
        self.i = -1  # index สำหรับนับจำนวนuser

        # โหลดโมเดล YOLO
        self.YOLO = YOLO(config.INSERT_YOLO_MODEL)

        # augmentation pipeline
        self.transform = A.Compose([
            # สุ่มความสว่างของรูป
            A.RandomBrightnessContrast(p=config.AUG_BRIGHTNESS_CONTRAST_PROB),  
            # สุ่มqualityรูป       
            A.ImageCompression(
                quality_lower=config.AUG_COMPRESSION_QUALITY_LOW, 
                quality_upper=config.AUG_COMPRESSION_QUALITY_HIGH, 
                p=1
            ), 
            # เลื่อนหมุนรูป
            A.ShiftScaleRotate(
                shift_limit=config.AUG_SHIFT_LIMIT, 
                scale_limit=config.AUG_SCALE_LIMIT, 
                rotate_limit=config.AUG_ROTATE_LIMIT, 
                p=config.AUG_SHIFT_SCALE_ROTATE_PROB
            ), 
            # กลัยรูป
            A.HorizontalFlip(p=config.AUG_HORIZONTAL_FLIP_PROB),                   
        ])


    def augment(self, image_array, save_dir, base_filename, num_aug=None):
        # ฟังก์สำหรับ augment รูปภาพ
        if num_aug is None:
            num_aug = config.NUM_AUGMENTATIONS
            
        saved_paths = []
        for i in range(num_aug):
            augmented = self.transform(image=image_array)
            aug_image = augmented["image"]
            aug_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
            aug_file = f"{os.path.splitext(base_filename)[0]}_aug{i+1}.jpg"
            aug_save_path = os.path.join(save_dir, aug_file)
            cv2.imwrite(aug_save_path, aug_bgr)
            print(f"saved augment images: {aug_save_path}")
            saved_paths.append(aug_save_path)
        return saved_paths
    
    
    def show_all_images(self, image_paths):
        # แสดงรูปภาพทั้งหมด
        num_images = len(image_paths)
        cols = config.DISPLAY_COLS
        rows = math.ceil(num_images / cols)
        plt.figure(figsize=(config.FIGURE_SIZE_WIDTH, config.FIGURE_SIZE_HEIGHT_PER_ROW * rows))
        
        for idx, img_path in enumerate(image_paths):
            img = mpimg.imread(img_path)
            plt.subplot(rows, cols, idx + 1)
            plt.imshow(img)
            plt.axis('off')
            plt.title(os.path.basename(img_path))
        
        plt.tight_layout()
        plt.show()


    def import_pic(self):
        # ฟังก์หลักสำหรับเพิ่มuserและรูปภาพ
        os.system('cls')
        base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)
        os.makedirs(base_dir, exist_ok=True)  # สร้างโฟลเดอร์ถ้ายังไม่มี

        while True:  # loopรับชื่อuser
            username = input("Please input your name: ").strip()

            # ตรวจสอบว่าชื่อว่างมั้ย
            if not username:
                print("A name cannot be empty.")
                continue 

            # ตรวจสอบว่าชื่อซ้ำมั้ย
            check_folder = [folder.lower() for folder in os.listdir(base_dir)]
            if username.lower() in check_folder:
                print("This username already exists.\nPlease create a new username")
                continue
            
            # รับข้อมูลผู้ใช้
            email = input("email: ")
            phone = input("phone number: ")
            dep = input("department: ")
            
            # แสดงข้อมูลผู้ใช้
            os.system('cls')
            print("USER INFO\n" + "-"*38)
            print(f"username: {username}\nemail: {email}\nphone number: {phone}\ndepartment: {dep}\n")
            
            while True:  # loop สำหรับการยืนยัน
                con = input("want to continue with this user? (y/n): ").lower()
                if con == 'y':
                    # สร้าง fold สำหรับ user
                    save_dir = os.path.join(base_dir, username)
                    os.makedirs(save_dir, exist_ok=True)
                    self.user.append((username, email, phone, dep))
                    self.i += 1
                    
                    print(f"User '{username}' created. Please select images.")
                    
                    # เปิด tab ไว่เลือกรูป
                    root = Tk()
                    root.withdraw()
                    root.update()
                    file_paths = filedialog.askopenfilenames(
                        title="Select images",
                        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.jfif")]
                    )
                    root.destroy()
                    
                    # ถ้าไม่ได้เลือกรูป ให้ลบข้อมูลผู้ใช้
                    if not file_paths:
                        print("No images selected. Deleting user data.")
                        shutil.rmtree(save_dir)
                        self.user.pop(self.i - 1)
                        self.i -= 1
                    else:
                        # ประมวลผลรูปภาพที่เลือก
                        for path in file_paths:
                            try:
                                with Image.open(path) as img:
                                    filename = os.path.basename(path)
                                    save_path = os.path.join(save_dir, filename)
                                    img.save(save_path)
                                    print(f"Saved: {save_path}")
                                    
                                    # cropface
                                    crop_face = self.extract_face(save_path, required_size=config.INSERT_FACENET_SIZE)
                                    if crop_face is not None:
                                        cropped_save_path = os.path.join(save_dir, "cropped_" + filename)
                                        Image.fromarray(crop_face).save(cropped_save_path)

                                        # ทำ augmentation 
                                        augmented_image_paths = self.augment(crop_face, save_dir, filename)
                                        self.show_all_images(augmented_image_paths)
                                    
                                    # ลบรูปต้นฉบับ
                                    if os.path.exists(save_path):
                                        os.remove(save_path)
                                        print(f"Deleted original image: {save_path}")
                                        
                            except Exception as e:
                                print(f"Can't process picture '{path}': {e}")
                    
                    print(f"\nTotal users: {len(self.user)}")
                    
                    # ถามว่าต้องการเพิ่มuserอีกหรือไม่
                    while True:
                        con2 = input("Do you want to create more users? (y/n): ").lower()
                        if con2 == 'y':
                            os.system('cls')
                            break
                        elif con2 == 'n':
                            return
                        else:
                            print("Please input 'y' or 'n'.")
                    break
                
                elif con == 'n':
                    os.system('cls')
                    while True:
                        con2 = input("Do you want to create another user or quit to main menu? (c/q): ").lower()
                        if con2 == 'c':
                            os.system('cls')
                            break
                        elif con2 == 'q':
                            return
                        else:
                            print("Please input 'c' or 'q'.")
                    break
                
                else:
                    print("Please input 'y' or 'n'.")


    def load_faces(self, dir):
        # โหลดรูปใบหน้าจากfolder
        FACES = []
        for im_name in os.listdir(dir):
            try:
                path = os.path.join(dir, im_name)
                image = Image.open(path)
                image = image.convert('RGB')
                image_np = np.asarray(image)
                FACES.append(image_np)
            except Exception as e:
                print(f"Failed to load face from {im_name}: {e}")
        return FACES

    def load_classes(self):
        # โหลดรูปภาพและชื่อuserทั้งหมด
        print("loadclass func")
        self.X = []  # array สำหรับเก็บรูป cropface
        self.Y = []  # array สำหรับเก็บ username
        
        for sub_dir in os.listdir(self.directory):
            path = os.path.join(self.directory, sub_dir)
            if os.path.isdir(path):
                FACES = self.load_faces(path)
                labels = [sub_dir] * len(FACES)
                print(f"Loaded successfully: {len(labels)} from {sub_dir}")
                self.X.extend(FACES)
                self.Y.extend(labels)
                if len(FACES) == 0:
                    print("1")
                    print("there is no images")
                    break
        return np.asarray(self.X), np.asarray(self.Y)
    
    def load_faces_pararell(self, directory):
        # โหลดรูป face crop
        image_paths = [os.path.join(directory, fname) for fname in os.listdir(directory)]
        faces = []

        with ProcessPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
            results = executor.map(self.extract_face_safe, image_paths)

        for face in results:
            if face is not None:
                faces.append(face)
        return faces
    
    def extract_face(self, filename, required_size=None):
        if required_size is None:
            required_size = config.INSERT_FACENET_SIZE
            
        try:
            print("extract faces")
            image = Image.open(filename)
            image = image.convert('RGB')
            pixels = np.asarray(image)

            # mtcnn detect face
            results = self.detector.detect_faces(pixels)

            if not results:
                print(f"No face detected in {filename}")
                return None

            # เอาตำแหน่ง bbox ที่เจอใบหน้า user
            x1, y1, width, height = results[0]['box']
            x1, y1 = abs(x1), abs(y1)
            x2, y2 = x1 + width, y1 + height

            # resize รูปละแปลงเป็น array (160 x 160)
            face = pixels[y1:y2, x1:x2]
            image = Image.fromarray(face)
            image = image.resize(required_size)
            return np.asarray(image)

        except Exception as e:
            print(f"Error in extract_face({filename}): {e}")
            return None
       

    def plot_images(self):
        # แสดงรูปภาพทั้งหมด
        print("plotimage func")
        cols = config.DISPLAY_COLS
        nrows = len(self.Y) // cols + 1
        plt.figure(figsize=(config.FIGURE_SIZE_WIDTH, config.FIGURE_SIZE_HEIGHT_PER_ROW * nrows))
        
        for num, image in enumerate(self.X):
            plt.subplot(nrows, cols, num + 1)
            plt.imshow(image)
            plt.axis('off')
            plt.title(self.Y[num], fontsize=12)

        plt.tight_layout()
        plt.show()

    def get_embedding(self, face_img):
        # สร้าง embedding จากรูปใบหน้า
        face_img = face_img.astype('float32')
        face_img = np.expand_dims(face_img, axis=0) 
        yhat = self.embed.embeddings(face_img)
        return yhat[0]
    
    def del_userfol(self):
        # ฟังก์ชันลบuser
        while True:
            print("DELETE USER MENU\n-------------------------")
            num = -1
            base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)
            folders = [folder for folder in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, folder))]
            
            if not folders:
                os.system('cls')
                print("No user found")
                break 
                
            print("No.         username\n")  
            for folder in folders:
                num += 1
                print(num, "     ", f" -  {folder}")
                
            index = input("\nPlease input number (input 'end' to quit): ")
            if index == "end":
                os.system('cls')
                break

            if index.isdigit():  # int or not?
                idx = int(index)  # แปลงเป็น int
                base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)
                folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]

                if idx < 0 or idx >= len(folders):  # ตรวจสอบว่า index อยู่ใน length มั้ย
                    print("index out of range (1)")
                    continue
                    
                folder_to_del = folders[idx]
                os.system('cls')

                print(f"""
Do u want to recheck images of {folder_to_del} ?
press 'y' to check images 'n' to skip
""")
                while True:
                    con = input("input (y/n): ").lower()
                    if con == 'y':
                        os.system('cls')
                        self.review_img(idx)
                        pass
                    elif con == 'n':
                        os.system('cls')
                        break
                    else:
                        print("Pease input y or n !!!")
                    

                print(f"do you want to delete user {folder_to_del}")
                insert = input("\ninput (y/n): ").strip().lower()
                if insert == "y":
                    folder_path = os.path.join(base_dir, folder_to_del)
                    try:
                        shutil.rmtree(folder_path)
                        print(f"delete user: {folder_to_del}")
                        print(f"username before delete: {self.user}")
                        self.user.pop(idx)
                        print(f"username after delete: {self.user}")
                        self.i -= 1
                        print(f"current index: {self.i}")
                    except Exception as e:
                        print(f"error deleting folder {e}")
                elif insert == "n":
                    print("cancel to delete")
                    os.system('cls')
                else:
                    print("Please input y or n")       
                
            else:
                print("Please input a valid value (y/n)")

    def review_img(self, idx1):
        # ฟังก์ชันตรวจสอบรูปภาพของผู้ใช้
        print("user images\n-----------------------------")
        base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)
        folders = [folder for folder in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, folder))]
        if not folders:
            print("There is no user")
            return

        index = idx1
        idx = int(index)  
        base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)
        folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]

        if idx < 0 or idx >= len(folders): 
            print("index out of range (2)")
            return 

        folder_to_show = folders[idx]
        folder_path = os.path.join(base_dir, folder_to_show)
        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', 'jpg', 'jfif', 'gif', 'HEIC'))]

        if not images:
            print("This user have no images")
            return
                
        print("total images: ", len(images))

        n = len(images)
        cols = config.DISPLAY_COLS
        rows = math.ceil(n / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(config.FIGURE_SIZE_WIDTH, config.FIGURE_SIZE_HEIGHT_PER_ROW * rows))
        axes = axes.flatten() if n > 1 else [axes]

        for ax in axes[n:]:
            ax.axis('off')  

        for i, img_name in enumerate(images):
            img_path = os.path.join(folder_path, img_name)
            img = mpimg.imread(img_path)
            axes[i].imshow(img)
            axes[i].set_title(img_name)
            axes[i].axis('off')

        plt.tight_layout()
        plt.show() 

def chk_saved_img():
    # ตรวจสอบรูปภาพที่บันทึกไว้
    print("check images")
    base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)
    if not os.path.isdir(base_dir):
        print("there is no folder image")
        return
        
    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]

    if folders:
        print(f"name: {len(folders)}")
    elif not folders:
        print("there is no folder")
        print("Please input images first")
        return


def save_npz(EMBEDDED_X, Y):
    # save embedding เป็นไฟล์ npz
    save_dir = os.path.join(os.getcwd(), config.EMBEDDING_DIR)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, config.EMBEDDING_FILENAME)
    np.savez_compressed(save_path, EMBEDDED_X, Y)    


def insert_db(user_data, embeddings):
    # insert database
    print(f"Insert_db called with {len(user_data)} users and {len(embeddings)} embeddings")

    if len(user_data) == 0:
        print("No user data to insert.")
        return

    conn = psycopg2.connect(**config.DB_CONFIG)
    register_vector(conn)
    cur = conn.cursor()

    try:
        user_ids = []

        for (username, email, phone, department) in user_data:
            print(f"Processing user {username}")
            cur.execute("SELECT id FROM vgg_emp WHERE name = %s", (username,))
            row = cur.fetchone()
            if row:
                user_id = row[0]
                cur.execute("""
                    UPDATE vgg_emp SET email = %s, phone = %s, department = %s WHERE id = %s
                """, (email, phone, department, user_id))
            else:
                cur.execute("""
                    INSERT INTO vgg_emp (name, email, phone, department) VALUES (%s, %s, %s, %s) RETURNING id
                """, (username, email, phone, department))
                user_id = cur.fetchone()[0]
            user_ids.append(user_id)

        conn.commit()

        if len(user_ids) == 1 and len(embeddings) > 1:
            user_ids = user_ids * len(embeddings)  

        if len(user_ids) != len(embeddings):
            print(f"Warning: user_ids ({len(user_ids)}) and embeddings ({len(embeddings)}) count do not match!")

        insert_embeddings = []
        for user_id, emb in zip(user_ids, embeddings):
            norm_emb = emb / np.linalg.norm(emb)
            insert_embeddings.append((user_id, norm_emb.tolist()))

        sql = "INSERT INTO vgg_emb (employee_id, embedding) VALUES %s"
        execute_values(cur, sql, insert_embeddings)
        conn.commit()

        print(f"Insert data success.")

    except Exception as e:
        print("Error during DB insert:", e)
        conn.rollback()

    finally:
        cur.close()
        conn.close()
      

def delete_img():
    # ลบรูปทั้งหมดใน saved_images
    base_dir = os.path.join(os.getcwd(), config.BASE_SAVE_DIR)

    if not os.path.exists(base_dir):
        print("No 'saved_images' directory found.")
        return

    for folder_name in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder_name)
        if os.path.isdir(folder_path):
            try:
                shutil.rmtree(folder_path)
            except Exception as e:
                print(f"Error deleting {folder_path}: {e}")


def delete_embed():
    # ลบไฟล์ embedding
    file_path = os.path.join(os.getcwd(), config.EMBEDDING_DIR, config.EMBEDDING_FILENAME)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Error deleting file: {e}")
    else:
        print("NPZ file not found.")


    
if __name__ == "__main__":
    os.system('cls')
    loader = INSERTIMAGE(config.BASE_SAVE_DIR)
    
    while True:
        print("""          
Please select menu:
add user (press c to continue)
delete user (press d to delete)
insert to database (press f to insert)
exit (press q to exit)
        """        
        )
        
        insert = str(input("insert: "))
        if insert == "c" or insert == "C":
            user = loader.import_pic()
            os.system('cls')

        elif insert == "d" or insert == "D":
            os.system('cls')
            loader.del_userfol()

        elif insert == 'f' or insert == 'F':
            while True:
                print("Available", loader.user)
                chk_saved_img()
                X, Y = loader.load_classes()
                
                while True:
                    con = input("Do you want to continue? (y/n) ")
                    if con == 'y' or con == 'Y':
                        print("before embed")
                        EMBEDDED_X = []
                        if X.size <= 0:  # check array 
                            print("Please register to input an image")
                            break
                        print("check empty embed")
                        for img in X:
                            EMBEDDED_X.append(loader.get_embedding(img))
                        

                        save_npz(EMBEDDED_X, Y)
                        print("Available", loader.user)
                        insert_db(loader.user, EMBEDDED_X)
                        loader.user.clear()  # ล้าง array list user
                        print("current available users: ", loader.user)
                        loader.i = -1  # reset index
                        delete_img()
                        delete_embed()
                        break
                    elif con == 'n' or con == 'N':
                        break
                    else:
                        print("Please insert y or n")
                os.system('cls')
                break

        elif insert == "q" or insert == "Q":
            break

        else:
            os.system('cls')
            print("Please insert 'c' or 'q' !")
    os.system('cls')