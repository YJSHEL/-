import tkinter as tk
from tkinter import filedialog, messagebox
from ultralytics import YOLO
from PIL import Image, ImageTk
import os
import cv2
import threading
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import re
import datetime
import shutil
import webbrowser

# 加载 YOLO 模型
model = YOLO(r'C:\Users\87614\PycharmProjects\PythonProject\fruit big work\runs\detect\train2\weights\best.pt')

# 创建主窗口
root = tk.Tk()
root.title("水果识别系统")
root.geometry("1200x900")
root.minsize(1000, 800)

# 全局变量
image_paths = []
current_index = 0
camera_running = False
video_processing = False
detection_history = []
selected_model_dir = None
cap = None  # 摄像头对象
current_camera_frame = None  # 当前摄像头帧
save_dir = "detection_results"  # 统一保存目录
os.makedirs(save_dir, exist_ok=True)

# 模型信息
model_info = {
    "name": "YOLOv8",
    "version": "v8.0",
    "trained_on": "Fruit Recognition Dataset (v3)",
    "accuracy": "95%",
    "last_trained": "2025-05-23",
    "classes": ["apple", "banana", "orange"]
}

# 语言设置
LANGUAGES = {
    "zh": {
        "title": "水果识别系统",
        "select_images": "选择图片",
        "run_detection": "识别水果",
        "generate_report": "生成报告",
        "save_result": "保存结果",
        "view_history": "查看历史记录",
        "select_model": "选择模型",
        "model_info": "模型信息",
        "camera": "摄像头识别",
        "stop_camera": "关闭摄像头",
        "save_camera": "保存当前画面",
        "open_save_dir": "打开保存目录",
        "video": "导入视频识别",
        "stop_video": "停止视频识别",
        "compare": "图像对比",
        "auto_save": "自动保存",
        "image_data": "图片数据",
        "fruit_info": "水果信息",
        "exit": "退出系统",
        "status_ready": "就绪",
        "status_processing": "处理中...",
        "status_camera_on": "摄像头运行中",
        "status_video_processing": "视频处理中"
    },
    "en": {
        "title": "Fruit Recognition System",
        "select_images": "Select Images",
        "run_detection": "Recognize Fruits",
        "generate_report": "Generate Report",
        "save_result": "Save Result",
        "view_history": "View History",
        "select_model": "Select Model",
        "model_info": "Model Info",
        "camera": "Camera Recognition",
        "stop_camera": "Stop Camera",
        "save_camera": "Save Current Frame",
        "open_save_dir": "Open Save Directory",
        "video": "Import Video Recognition",
        "stop_video": "Stop Video Recognition",
        "compare": "Image Comparison",
        "auto_save": "Auto Save",
        "image_data": "Image Data",
        "fruit_info": "Fruit Information",
        "exit": "Exit System",
        "status_ready": "Ready",
        "status_processing": "Processing...",
        "status_camera_on": "Camera is running",
        "status_video_processing": "Video processing"
    }
}

current_language = tk.StringVar(value="zh")

# 水果信息数据库
FRUIT_INFO = {
    "zh": {
        "apple": {
            "description": "苹果是一种常见的水果，富含维生素C，有多种颜色，如红色、绿色和黄色。",
            "features": "口感脆甜，营养丰富。",
            "origin": "原产于中亚地区，现在世界各地均有种植。"
        },
        "banana": {
            "description": "香蕉是一种热带水果，富含钾元素，形状弯曲，外皮呈黄色。",
            "features": "易于消化，富含能量。",
            "origin": "原产于东南亚，是世界上最受欢迎的水果之一。"
        },
        "orange": {
            "description": "橙子是一种柑橘类水果，富含维生素C，外皮呈橙色，汁水丰富。",
            "features": "酸甜可口，有助于增强免疫力。",
            "origin": "原产于中国南部，现在在热带和亚热带地区广泛种植。"
        }
    },
    "en": {
        "apple": {
            "description": "An apple is a common fruit rich in vitamin C, available in various colors such as red, green, and yellow.",
            "features": "Crisp and sweet, nutritionally rich.",
            "origin": "Native to Central Asia, now cultivated worldwide."
        },
        "banana": {
            "description": "A banana is a tropical fruit rich in potassium, with a curved shape and yellow peel.",
            "features": "Easy to digest and energy-rich.",
            "origin": "Native to Southeast Asia, one of the world's most popular fruits."
        },
        "orange": {
            "description": "An orange is a citrus fruit rich in vitamin C, with an orange peel and juicy interior.",
            "features": "Tangy and sweet, boosts immunity.",
            "origin": "Native to southern China, now widely grown in tropical and subtropical regions."
        }
    }
}

# 更新状态栏
def update_status(message):
    status_bar.config(text=message)
    root.update_idletasks()

# 图片处理功能
def select_images():
    global image_paths, current_index
    paths = filedialog.askopenfilenames(title=LANGUAGES[current_language.get()]["select_images"],
                                        filetypes=[("图片文件", "*.jpg *.png *.jpeg *.bmp")])
    if paths:
        image_paths = list(paths)
        current_index = 0
        show_current_image()
        show_image_data()
        update_status(f"{LANGUAGES[current_language.get()]['status_ready']} - 已加载 {len(image_paths)} 张图片")

def show_current_image():
    if not image_paths:
        return

    img_path = image_paths[current_index]
    try:
        img = Image.open(img_path)

        # 计算适合画布的尺寸
        canvas_width = display_canvas.winfo_width() - 20
        canvas_height = display_canvas.winfo_height() - 20

        # 保持宽高比调整大小
        img_ratio = img.width / img.height
        canvas_ratio = canvas_width / canvas_height

        if img_ratio > canvas_ratio:
            new_width = canvas_width
            new_height = int(canvas_width / img_ratio)
        else:
            new_height = canvas_height
            new_width = int(canvas_height * img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)

        img_tk = ImageTk.PhotoImage(img)
        display_canvas.create_image((canvas_width - new_width) // 2 + 10,
                                   (canvas_height - new_height) // 2 + 10,
                                   anchor="nw", image=img_tk)
        display_canvas.image = img_tk

        # 更新导航信息
        nav_label.config(text=f"图片 {current_index + 1}/{len(image_paths)}: {os.path.basename(img_path)}")

    except Exception as e:
        messagebox.showerror("错误", f"无法打开图片：{e}")

def next_image():
    global current_index
    if len(image_paths) == 0:
        return
    current_index = (current_index + 1) % len(image_paths)
    show_current_image()
    show_image_data()

def prev_image():
    global current_index
    if len(image_paths) == 0:
        return
    current_index = (current_index - 1 + len(image_paths)) % len(image_paths)
    show_current_image()
    show_image_data()

def run_detection():
    if not image_paths:
        messagebox.showwarning("警告", LANGUAGES[current_language.get()]["select_images"])
        return

    update_status(LANGUAGES[current_language.get()]["status_processing"])

    img_path = image_paths[current_index]

    try:
        # 使用线程防止界面冻结
        def detection_thread():
            results = model(img_path, save=True)

            # 获取最新预测目录
            predict_dirs = [d for d in os.listdir(os.path.join("runs", "detect")) if d.startswith('predict')]
            if predict_dirs:
                latest_predict_dir = max(predict_dirs,
                                         key=lambda x: os.path.getmtime(os.path.join("runs", "detect", x)))
                result_path = os.path.join("runs", "detect", latest_predict_dir, os.path.basename(img_path))

                if os.path.exists(result_path):
                    # 在主线程中更新UI
                    root.after(0, lambda: show_detection_result(result_path, results))
                else:
                    root.after(0, lambda: messagebox.showerror("错误", "未找到识别结果"))
            else:
                root.after(0, lambda: messagebox.showerror("错误", "预测目录不存在"))

            root.after(0, lambda: update_status(LANGUAGES[current_language.get()]["status_ready"]))

        threading.Thread(target=detection_thread, daemon=True).start()

    except Exception as e:
        messagebox.showerror("错误", f"识别过程中出错：{e}")
        update_status(LANGUAGES[current_language.get()]["status_ready"])

def show_detection_result(result_path, results):
    try:
        img = Image.open(result_path)

        # 计算适合画布的尺寸
        canvas_width = display_canvas.winfo_width() - 20
        canvas_height = display_canvas.winfo_height() - 20

        # 保持宽高比调整大小
        img_ratio = img.width / img.height
        canvas_ratio = canvas_width / canvas_height

        if img_ratio > canvas_ratio:
            new_width = canvas_width
            new_height = int(canvas_width / img_ratio)
        else:
            new_height = canvas_height
            new_width = int(canvas_height * img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)

        img_tk = ImageTk.PhotoImage(img)
        display_canvas.create_image((canvas_width - new_width) // 2 + 10,
                                   (canvas_height - new_height) // 2 + 10,
                                   anchor="nw", image=img_tk)
        display_canvas.image = img_tk

        # 显示检测到的水果信息
        show_detected_fruits(results)

    except Exception as e:
        messagebox.showerror("错误", f"无法显示识别结果：{e}")

def show_detected_fruits(results):
    # 清空前一个结果
    for widget in result_frame.winfo_children():
        widget.destroy()

    if not results or len(results[0].boxes) == 0:
        tk.Label(result_frame, text="未检测到水果", font=("Arial", 12)).pack(pady=10)
        return

    class_names = results[0].names
    boxes = results[0].boxes

    # 统计检测结果
    detection_stats = {}
    for box in boxes:
        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        if class_name in detection_stats:
            detection_stats[class_name] += 1
        else:
            detection_stats[class_name] = 1

    # 显示统计信息
    tk.Label(result_frame, text="检测到的水果:", font=("Arial", 12, "bold")).pack(anchor="w", padx=5, pady=5)

    for fruit, count in detection_stats.items():
        frame = tk.Frame(result_frame)
        frame.pack(fill="x", padx=5, pady=2)

        lang = current_language.get()
        fruit_name = fruit

        tk.Label(frame, text=f"{fruit_name}: {count}处", font=("Arial", 11)).pack(side="left")

        # 添加查看详情按钮
        info_btn = tk.Button(frame, text="详情", command=lambda f=fruit: show_fruit_info(f),
                             font=("Arial", 9), bg="#3498db", fg="white", width=5)
        info_btn.pack(side="right", padx=5)

def show_fruit_info(fruit_name):
    info_window = tk.Toplevel(root)
    info_window.title(f"{fruit_name} - {LANGUAGES[current_language.get()]['fruit_info']}")
    info_window.geometry("600x400")

    lang = current_language.get()
    fruit_info = FRUIT_INFO.get(lang, {}).get(fruit_name, {
        "description": "暂无描述",
        "features": "暂无特点",
        "origin": "暂无产地信息"
    })

    text_frame = tk.Frame(info_window, padx=10, pady=10)
    text_frame.pack(fill="both", expand=True)

    # 添加滚动条
    scrollbar = tk.Scrollbar(text_frame)
    scrollbar.pack(side="right", fill="y")

    text = tk.Text(text_frame, wrap="word", yscrollcommand=scrollbar.set,
                   font=("Arial", 11), padx=10, pady=10)
    text.pack(fill="both", expand=True)

    scrollbar.config=text(command.yview)

    # 插入水果信息
    text.insert("end", "水果描述:\n", "bold")
    text.insert("end", fruit_info["description"] + "\n\n")

    text.insert("end", "水果特点:\n", "bold")
    text.insert("end", fruit_info["features"] + "\n\n")

    text.insert("end", "产地信息:\n", "bold")
    text.insert("end", fruit_info["origin"])

    # 配置标签样式
    text.tag_config("bold", font=("Arial", 11, "bold"))

    text.config(state="disabled")

# 生成水果识别报告
def generate_report():
    if not image_paths:
        messagebox.showwarning("警告", LANGUAGES[current_language.get()]["select_images"])
        return

    img_path = image_paths[current_index]

    try:
        update_status(LANGUAGES[current_language.get()]["status_processing"])

        # 使用线程防止界面冻结
        def report_thread():
            results = model(img_path)
            if not results or len(results[0].boxes) == 0:
                root.after(0, lambda: show_report_window("未检测到水果"))
                root.after(0, lambda: update_status(LANGUAGES[current_language.get()]["status_ready"]))
                return

            class_names = results[0].names
            boxes = results[0].boxes

            report_text = f"图片名称: {os.path.basename(img_path)}\n"
            report_text += f"分析时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            report_text += "=" * 30 + "\n"
            report_text += "水果识别结果:\n\n"

            detection_stats = {}
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = class_names[class_id]

                if class_name in detection_stats:
                    detection_stats[class_name]["count"] += 1
                    detection_stats[class_name]["confidences"].append(confidence)
                else:
                    detection_stats[class_name] = {
                        "count": 1,
                        "confidences": [confidence]
                    }

            if not detection_stats:
                report_text += "未检测到水果\n"
            else:
                for fruit, stats in detection_stats.items():
                    avg_confidence = sum(stats["confidences"]) / len(stats["confidences"])
                    lang = current_language.get()

                    fruit_info = FRUIT_INFO.get(lang, {}).get(fruit, {
                        "description": "暂无描述",
                        "features": "暂无特点",
                        "origin": "暂无产地信息"
                    })

                    report_text += f"水果类型: {fruit}\n"
                    report_text += f"检测数量: {stats['count']}处\n"
                    report_text += f"平均置信度: {avg_confidence:.2%}\n"
                    report_text += "-" * 20 + "\n"

            # 添加水果信息
            report_text += "\n水果信息:\n"
            for fruit in detection_stats.keys():
                lang = current_language.get()
                fruit_info = FRUIT_INFO.get(lang, {}).get(fruit, {
                    "description": "暂无描述",
                    "features": "暂无特点",
                    "origin": "暂无产地信息"
                })

                report_text += f"\n{fruit}:\n"
                report_text += f"描述: {fruit_info['description']}\n"
                report_text += f"特点: {fruit_info['features']}\n"
                report_text += f"产地: {fruit_info['origin']}\n"

            # 在主线程中显示报告
            root.after(0, lambda: show_report_window(report_text))
            root.after(0, lambda: update_status(LANGUAGES[current_language.get()]["status_ready"]))

        threading.Thread(target=report_thread, daemon=True).start()

    except Exception as e:
        messagebox.showerror("错误", f"生成报告时出错：{e}")
        update_status(LANGUAGES[current_language.get()]["status_ready"])

def show_report_window(report_text):
    report_window = tk.Toplevel(root)
    report_window.title(LANGUAGES[current_language.get()]["generate_report"])
    report_window.geometry("700x600")

    # 创建文本框和滚动条
    frame = tk.Frame(report_window)
    frame.pack(fill="both", expand=True, padx=10, pady=10)

    scrollbar = tk.Scrollbar(frame)
    scrollbar.pack(side="right", fill="y")

    text = tk.Text(frame, wrap="word", yscrollcommand=scrollbar.set,
                   font=("Courier New", 11), padx=10, pady=10)
    text.pack(fill="both", expand=True)

    scrollbar.config(command=text.yview)

    # 插入报告内容
    text.insert("1.0", report_text)
    text.config(state="disabled")

    # 添加保存按钮
    def save_report():
        report_path = os.path.join(save_dir, f"report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        messagebox.showinfo("提示", f"报告已保存到: {report_path}")

    save_btn = tk.Button(report_window, text="保存报告", command=save_report,
                         font=("Arial", 11), bg="#3498db", fg="white")
    save_btn.pack(pady=10)

# 保存检测结果
def save_result():
    if not image_paths:
        return

    img_path = image_paths[current_index]

    try:
        # 确保有检测结果
        predict_dirs = [d for d in os.listdir(os.path.join("runs", "detect")) if d.startswith('predict')]
        if not predict_dirs:
            messagebox.showwarning("警告", "请先运行水果识别")
            return

        latest_predict_dir = max(predict_dirs, key=lambda x: os.path.getmtime(os.path.join("runs", "detect", x)))
        result_path = os.path.join("runs", "detect", latest_predict_dir, os.path.basename(img_path))

        if not os.path.exists(result_path):
            messagebox.showwarning("警告", "未找到识别结果")
            return

        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)

        # 生成唯一的文件名
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(save_dir, f"result_{timestamp}_{os.path.basename(img_path)}")

        # 复制文件
        shutil.copy2(result_path, save_path)

        messagebox.showinfo("提示", f"识别结果已保存到: {save_path}")

    except Exception as e:
        messagebox.showerror("错误", f"保存结果时出错: {e}")

# 查看历史记录
def view_history():
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    history_files = [f for f in os.listdir(save_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not history_files:
        messagebox.showinfo("提示", "暂无历史记录")
        return

    history_window = tk.Toplevel(root)
    history_window.title(LANGUAGES[current_language.get()]["view_history"])
    history_window.geometry("800x600")

    # 创建带滚动条的画布
    canvas = tk.Canvas(history_window)
    scrollbar = tk.Scrollbar(history_window, orient="vertical", command=canvas.yview)
    scrollable_frame = tk.Frame(canvas)

    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")
        )
    )

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    # 显示历史图片
    for i, file in enumerate(history_files):
        frame = tk.Frame(scrollable_frame, bd=2, relief="groove", padx=5, pady=5)
        frame.pack(fill="x", padx=5, pady=5)

        # 加载缩略图
        img_path = os.path.join(save_dir, file)
        try:
            img = Image.open(img_path)
            img.thumbnail((150, 150))
            img_tk = ImageTk.PhotoImage(img)

            label = tk.Label(frame, image=img_tk)
            label.image = img_tk
            label.pack(side="left", padx=5, pady=5)

            # 文件信息
            info_frame = tk.Frame(frame)
            info_frame.pack(side="left", fill="both", expand=True)

            tk.Label(info_frame, text=f"文件名: {file}", font=("Arial", 10), anchor="w").pack(fill="x")
            tk.Label(info_frame, text=f"大小: {os.path.getsize(img_path) / 1024:.1f} KB",
                     font=("Arial", 10), anchor="w").pack(fill="x")
            tk.Label(info_frame, text=f"修改时间: {datetime.datetime.fromtimestamp(os.path.getmtime(img_path))}",
                     font=("Arial", 10), anchor="w").pack(fill="x")

            # 查看按钮
            def view_image(path=img_path):
                img = Image.open(path)
                img.show()

            view_btn = tk.Button(frame, text="查看", command=view_image,
                                 font=("Arial", 10), bg="#3498db", fg="white")
            view_btn.pack(side="right", padx=5)

        except Exception as e:
            tk.Label(frame, text=f"无法加载图片: {file} ({str(e)})").pack()

# 加载自定义模型
def load_custom_model():
    global model, selected_model_dir
    model_path = filedialog.askopenfilename(
        title=LANGUAGES[current_language.get()]["select_model"],
        filetypes=[("模型文件", "*.pt")]
    )
    if model_path:
        try:
            model = YOLO(model_path)
            selected_model_dir = os.path.dirname(model_path)
            messagebox.showinfo("提示", f"已加载模型: {os.path.basename(model_path)}")
            update_status(f"{LANGUAGES[current_language.get()]['status_ready']} - 模型: {os.path.basename(model_path)}")
        except Exception as e:
            messagebox.showerror("错误", f"加载模型失败: {e}")

# 显示模型信息
def show_model_info():
    info_window = tk.Toplevel(root)
    info_window.title(LANGUAGES[current_language.get()]["model_info"])
    info_window.geometry("500x400")

    lang = current_language.get()

    text_frame = tk.Frame(info_window, padx=10, pady=10)
    text_frame.pack(fill="both", expand=True)

    # 添加滚动条
    scrollbar = tk.Scrollbar(text_frame)
    scrollbar.pack(side="right", fill="y")

    text = tk.Text(text_frame, wrap="word", yscrollcommand=scrollbar.set,
                   font=("Arial", 11), padx=10, pady=10)
    text.pack(fill="both", expand=True)

    scrollbar.config(command=text.yview)

    # 插入模型信息
    text.insert("end", "模型基本信息:\n", "bold")
    text.insert("end", f"名称: {model_info['name']}\n")
    text.insert("end", f"版本: {model_info['version']}\n")
    text.insert("end", f"训练数据集: {model_info['trained_on']}\n")
    text.insert("end", f"准确率: {model_info['accuracy']}\n")
    text.insert("end", f"最后训练时间: {model_info['last_trained']}\n\n")

    text.insert("end", "可识别的水果类型:\n", "bold")
    for fruit in model_info["classes"]:
        text.insert("end", f"- {fruit}\n")

    # 配置标签样式
    text.tag_config("bold", font=("Arial", 11, "bold"))

    text.config(state="disabled")

# 显示图片数据
def show_image_data():
    if not image_paths:
        return

    img_path = image_paths[current_index]

    try:
        img = Image.open(img_path)

        image_data_window = tk.Toplevel(root)
        image_data_window.title(LANGUAGES[current_language.get()]["image_data"])
        image_data_window.geometry("400x400")

        # 创建带滚动条的画布
        canvas = tk.Canvas(image_data_window)
        scrollbar = tk.Scrollbar(image_data_window, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # 添加图片数据
        tk.Label(scrollable_frame, text=f"图片名称: {os.path.basename(img_path)}",
                 font=("Arial", 11), anchor="w").pack(fill="x", padx=5, pady=5)
        tk.Label(scrollable_frame, text=f"路径: {img_path}",
                 font=("Arial", 10), anchor="w").pack(fill="x", padx=5, pady=2)
        tk.Label(scrollable_frame, text=f"格式: {img.format}",
                 font=("Arial", 10), anchor="w").pack(fill="x", padx=5, pady=2)
        tk.Label(scrollable_frame, text=f"尺寸: {img.width} × {img.height} 像素",
                 font=("Arial", 10), anchor="w").pack(fill="x", padx=5, pady=2)
        tk.Label(scrollable_frame, text=f"模式: {img.mode}",
                 font=("Arial", 10), anchor="w").pack(fill="x", padx=5, pady=2)

        # 如果有EXIF信息，显示部分EXIF
        exif = img._getexif()
        if exif:
            tk.Label(scrollable_frame, text="\nEXIF信息:",
                     font=("Arial", 11, "bold"), anchor="w").pack(fill="x", padx=5, pady=5)

            exif_tags = {
                256: '图像宽度',
                257: '图像高度',
                271: '相机品牌',
                272: '相机型号',
                306: '拍摄时间',
                36867: '原始时间',
                33434: '曝光时间',
                33437: '光圈值',
                34850: 'ISO感光度',
                37383: '焦距(mm)'
            }

            for tag, value in exif.items():
                if tag in exif_tags:
                    tk.Label(scrollable_frame, text=f"{exif_tags[tag]}: {value}",
                             font=("Arial", 10), anchor="w").pack(fill="x", padx=5, pady=1)

    except Exception as e:
        messagebox.showerror("错误", f"获取图片数据时出错: {e}")

# 摄像头识别功能
def camera_detection():
    global camera_running, cap, current_camera_frame  # 声明全局变量

    if camera_running:
        messagebox.showwarning("警告", "摄像头已经在运行中")
        return

    camera_running = True
    update_status(LANGUAGES[current_language.get()]["status_camera_on"])

    def capture_frames():
        global camera_running, cap, current_camera_frame  # 声明全局变量
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            camera_running = False
            return

        while camera_running:
            ret, frame = cap.read()
            if not ret:
                break

            current_camera_frame = frame.copy()

            # 进行检测
            results = model(frame)
            annotated_frame = results[0].plot()

            # 转换为PIL格式并显示
            img = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)

            # 计算适合画布的尺寸
            canvas_width = display_canvas.winfo_width() - 20
            canvas_height = display_canvas.winfo_height() - 20

            # 保持宽高比调整大小
            img_ratio = img.width / img.height
            canvas_ratio = canvas_width / canvas_height

            if img_ratio > canvas_ratio:
                new_width = canvas_width
                new_height = int(canvas_width / img_ratio)
            else:
                new_height = canvas_height
                new_width = int(canvas_height * img_ratio)

            img = img.resize((new_width, new_height), Image.LANCZOS)

            img_tk = ImageTk.PhotoImage(img)
            display_canvas.create_image((canvas_width - new_width) // 2 + 10,
                                       (canvas_height - new_height) // 2 + 10,
                                       anchor="nw", image=img_tk)
            display_canvas.image = img_tk

            root.update()
            cv2.waitKey(30)

        cap.release()
        cap = None
        current_camera_frame = None
        update_status(LANGUAGES[current_language.get()]["status_ready"])

    camera_thread = threading.Thread(target=capture_frames, daemon=True)
    camera_thread.start()

def stop_camera():
    global camera_running  # 声明全局变量
    camera_running = False

def save_camera_result():
    if not camera_running or current_camera_frame is None:
        messagebox.showwarning("警告", "摄像头未运行或没有可保存的画面")
        return

    try:
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)

        # 生成唯一的文件名
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(save_dir, f"camera_{timestamp}.jpg")

        # 保存当前帧
        cv2.imwrite(save_path, current_camera_frame)

        messagebox.showinfo("提示", f"摄像头画面已保存到: {save_path}")

    except Exception as e:
        messagebox.showerror("错误", f"保存摄像头画面时出错: {e}")

# 视频处理功能
def select_video():
    global video_processing
    if video_processing:
        messagebox.showwarning("警告", "请先停止当前视频处理！")
        return

    path = filedialog.askopenfilename(
        title="选择视频文件",
        filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.flv")]
    )
    if path:
        threading.Thread(target=process_video, args=(path,)).start()

def process_video(video_path):
    global video_processing
    video_processing = True
    update_status(LANGUAGES[current_language.get()]["status_video_processing"])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        messagebox.showerror("错误", "无法打开视频文件")
        video_processing = False
        update_status(LANGUAGES[current_language.get()]["status_ready"])
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 创建视频保存路径
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(save_dir, f"video_result_{timestamp}.avi")

    # 获取第一帧以确定视频尺寸
    ret, frame = cap.read()
    if not ret:
        messagebox.showerror("错误", "无法读取视频帧")
        video_processing = False
        update_status(LANGUAGES[current_language.get()]["status_ready"])
        return

    # 创建视频保存路径
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(save_dir, f"video_result_{timestamp}.avi")

    # 获取第一帧以确定视频尺寸
    ret, frame = cap.read()
    if not ret:
        messagebox.showerror("错误", "无法读取视频帧")
        video_processing = False
        update_status(LANGUAGES[current_language.get()]["status_ready"])
        return

    # 创建保存视频的对象
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame.shape[1], frame.shape[0]))

    # 显示处理进度
    progress_window = tk.Toplevel(root)
    progress_window.title("视频处理进度")
    progress_window.geometry("300x100")

    progress_bar = tk.Canvas(progress_window, width=250, height=20)
    progress_bar.pack(pady=10)
    progress_rect = progress_bar.create_rectangle(0, 0, 0, 20, fill="blue")

    progress_label = tk.Label(progress_window, text="处理中...")
    progress_label.pack(pady=10)

    current_frame = 0

    def update_progress():
        if video_processing:
            percent = int((current_frame / frame_count) * 100)
            progress_bar.coords(progress_rect, 0, 0, percent * 2.5, 20)
            progress_label.config(text=f"处理进度: {percent}%")
            progress_window.after(100, update_progress)

    update_progress()

    while video_processing:
        ret, frame = cap.read()
        if not ret:
            break

        current_frame += 1

        # 进行水果识别
        results = model(frame)
        annotated_frame = results[0].plot()

        # 保存到输出视频
        out.write(annotated_frame)

        # 显示处理后的一帧到主界面
        img = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)

        # 计算适合画布的尺寸
        canvas_width = display_canvas.winfo_width() - 20
        canvas_height = display_canvas.winfo_height() - 20

        # 保持宽高比调整大小
        img_ratio = img.width / img.height
        canvas_ratio = canvas_width / canvas_height

        if img_ratio > canvas_ratio:
            new_width = canvas_width
            new_height = int(canvas_width / img_ratio)
        else:
            new_height = canvas_height
            new_width = int(canvas_height * img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)

        img_tk = ImageTk.PhotoImage(img)
        display_canvas.create_image((canvas_width - new_width) // 2 + 10,
                                   (canvas_height - new_height) // 2 + 10,
                                   anchor="nw", image=img_tk)
        display_canvas.image = img_tk

        root.update()

        # 按ESC键可以停止处理
        if cv2.waitKey(30) == 27:
            break

    # 释放视频资源
    cap.release()
    out.release()
    video_processing = False
    update_status(LANGUAGES[current_language.get()]["status_ready"])
    progress_window.destroy()

    messagebox.showinfo("完成", f"视频处理完成，结果已保存到: {output_path}")

# 图像对比功能
def compare_images():
    if len(image_paths) < 2:
        messagebox.showwarning("警告", "请至少加载两张图片")
        return

    # 创建对比窗口
    compare_window = tk.Toplevel(root)
    compare_window.title(LANGUAGES[current_language.get()]["compare"])
    compare_window.geometry("1000x600")

    # 使用 Matplotlib 进行图像对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # 显示原始图像
    img1 = Image.open(image_paths[0])
    ax1.imshow(img1)
    ax1.set_title(f"原始图像: {os.path.basename(image_paths[0])}")
    ax1.axis('off')

    # 显示检测结果图像
    predict_dirs = [d for d in os.listdir(os.path.join("runs", "detect")) if d.startswith('predict')]
    if predict_dirs:
        latest_predict_dir = max(predict_dirs, key=lambda x: os.path.getmtime(os.path.join("runs", "detect", x)))
        result_path = os.path.join("runs", "detect", latest_predict_dir, os.path.basename(image_paths[0]))

        if os.path.exists(result_path):
            img2 = Image.open(result_path)
            ax2.imshow(img2)
            ax2.set_title("识别结果")
            ax2.axis('off')
        else:
            messagebox.showwarning("警告", "未找到识别结果")
    else:
        messagebox.showwarning("警告", "请先运行水果识别")

    # 将 Matplotlib 图表嵌入 Tkinter 窗口
    canvas = FigureCanvasTkAgg(fig, master=compare_window)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# 自动保存功能
auto_save_var = tk.BooleanVar(value=False)

def toggle_auto_save():
    if auto_save_var.get():
        messagebox.showinfo("提示", "自动保存已启用")
    else:
        messagebox.showinfo("提示", "自动保存已禁用")

# 主界面布局
# 创建菜单栏
menubar = tk.Menu(root)

file_menu = tk.Menu(menubar, tearoff=0)
file_menu.add_command(label=LANGUAGES[current_language.get()]["select_images"], command=select_images)
file_menu.add_command(label=LANGUAGES[current_language.get()]["save_result"], command=save_result)
file_menu.add_separator()
file_menu.add_command(label=LANGUAGES[current_language.get()]["open_save_dir"],
                      command=lambda: webbrowser.open(save_dir))
file_menu.add_separator()
file_menu.add_command(label=LANGUAGES[current_language.get()]["exit"], command=root.quit)
menubar.add_cascade(label="文件", menu=file_menu)

detect_menu = tk.Menu(menubar, tearoff=0)
detect_menu.add_command(label=LANGUAGES[current_language.get()]["run_detection"], command=run_detection)
detect_menu.add_command(label=LANGUAGES[current_language.get()]["generate_report"], command=generate_report)
detect_menu.add_command(label=LANGUAGES[current_language.get()]["compare"], command=compare_images)
detect_menu.add_separator()
detect_menu.add_command(label=LANGUAGES[current_language.get()]["camera"], command=camera_detection)
detect_menu.add_command(label=LANGUAGES[current_language.get()]["video"], command=select_video)
detect_menu.add_separator()
detect_menu.add_command(label=LANGUAGES[current_language.get()]["stop_camera"], command=stop_camera)
detect_menu.add_command(label=LANGUAGES[current_language.get()]["stop_video"], command=lambda: stop_video())
menubar.add_cascade(label="识别", menu=detect_menu)

model_menu = tk.Menu(menubar, tearoff=0)
model_menu.add_command(label=LANGUAGES[current_language.get()]["select_model"], command=load_custom_model)
model_menu.add_command(label=LANGUAGES[current_language.get()]["model_info"], command=show_model_info)
menubar.add_cascade(label="模型", menu=model_menu)

history_menu = tk.Menu(menubar, tearoff=0)
history_menu.add_command(label=LANGUAGES[current_language.get()]["view_history"], command=view_history)
history_menu.add_command(label=LANGUAGES[current_language.get()]["save_result"], command=save_result)
menubar.add_cascade(label="历史", menu=history_menu)

help_menu = tk.Menu(menubar, tearoff=0)
help_menu.add_command(label="关于",
                      command=lambda: messagebox.showinfo("关于", "水果识别系统\n版本 1.0\n2025"))
menubar.add_cascade(label="帮助", menu=help_menu)

root.config(menu=menubar)

# 主界面布局
main_frame = tk.Frame(root)
main_frame.pack(fill="both", expand=True, padx=10, pady=10)

# 左侧显示区域
left_frame = tk.Frame(main_frame, bd=2, relief="groove")
left_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

# 显示画布
display_canvas = tk.Canvas(left_frame, bg="lightgray")
display_canvas.pack(fill="both", expand=True)
display_canvas.bind("<Configure>", lambda e: show_current_image())

# 导航按钮
nav_frame = tk.Frame(left_frame)
nav_frame.pack(fill="x", padx=5, pady=5)

prev_btn = tk.Button(nav_frame, text="上一张", command=prev_image)
prev_btn.pack(side="left", padx=5)

next_btn = tk.Button(nav_frame, text="下一张", command=next_image)
next_btn.pack(side="left", padx=5)

nav_label = tk.Label(nav_frame, text="请加载图片")
nav_label.pack(side="left", fill="x", expand=True, padx=10)

# 右侧控制面板
right_frame = tk.Frame(main_frame, width=300)
right_frame.pack(side="right", fill="y", padx=5, pady=5)
right_frame.pack_propagate(False)

# 检测结果面板
result_frame = tk.Frame(right_frame, bd=2, relief="groove", height=200)
result_frame.pack(fill="x", padx=5, pady=5)
result_frame.pack_propagate(False)

result_title = tk.Label(result_frame, text="检测结果", font=("Arial", 12, "bold"))
result_title.pack(pady=5)

# 图片数据面板
data_frame = tk.Frame(right_frame, bd=2, relief="groove", height=150)
data_frame.pack(fill="x", padx=5, pady=5)
data_frame.pack_propagate(False)

data_title = tk.Label(data_frame, text="图片数据", font=("Arial", 12, "bold"))
data_title.pack(pady=5)

# 操作按钮
action_frame = tk.Frame(right_frame)
action_frame.pack(fill="x", padx=5, pady=5)

detect_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["run_detection"], command=run_detection)
detect_btn.pack(fill="x", padx=5, pady=5)

report_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["generate_report"], command=generate_report)
report_btn.pack(fill="x", padx=5, pady=5)

save_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["save_result"], command=save_result)
save_btn.pack(fill="x", padx=5, pady=5)

camera_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["camera"], command=camera_detection)
camera_btn.pack(fill="x", padx=5, pady=5)

video_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["video"], command=select_video)
video_btn.pack(fill="x", padx=5, pady=5)

# 添加关闭摄像头按钮
stop_camera_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["stop_camera"], command=stop_camera)
stop_camera_btn.pack(fill="x", padx=5, pady=5)

# 添加保存摄像头帧按钮
save_camera_btn = tk.Button(action_frame, text=LANGUAGES[current_language.get()]["save_camera"], command=save_camera_result)
save_camera_btn.pack(fill="x", padx=5, pady=5)

# 自动保存选项
auto_save_check = tk.Checkbutton(action_frame, text=LANGUAGES[current_language.get()]["auto_save"],
                                 variable=auto_save_var,
                                 command=toggle_auto_save)
auto_save_check.pack(anchor="w", padx=5, pady=5)

# 语言切换按钮
def toggle_language():
    if current_language.get() == "zh":
        current_language.set("en")
    else:
        current_language.set("zh")
    update_ui_language()

language_frame = tk.Frame(right_frame)
language_frame.pack(fill="x", padx=5, pady=5)

lang_label = tk.Label(language_frame, text="语言:")
lang_label.pack(side="left", padx=5)

lang_btn = tk.Button(language_frame, text="English" if current_language.get() == "zh" else "中文",
                     command=toggle_language)
lang_btn.pack(side="right", padx=5)

# 状态栏
status_bar = tk.Label(root, text=LANGUAGES[current_language.get()]["status_ready"], bd=1, relief="sunken", anchor="w")
status_bar.pack(side="bottom", fill="x")

# 更新UI语言
def update_ui_language():
    detect_btn.config(text=LANGUAGES[current_language.get()]["run_detection"])
    report_btn.config(text=LANGUAGES[current_language.get()]["generate_report"])
    save_btn.config(text=LANGUAGES[current_language.get()]["save_result"])
    camera_btn.config(text=LANGUAGES[current_language.get()]["camera"])
    video_btn.config(text=LANGUAGES[current_language.get()]["video"])
    stop_camera_btn.config(text=LANGUAGES[current_language.get()]["stop_camera"])
    save_camera_btn.config(text=LANGUAGES[current_language.get()]["save_camera"])
    auto_save_check.config(text=LANGUAGES[current_language.get()]["auto_save"])
    lang_label.config(text="语言:")
    lang_btn.config(text="English" if current_language.get() == "zh" else "中文")

    # 更新菜单栏
    file_menu.entryconfig(0, label=LANGUAGES[current_language.get()]["select_images"])
    file_menu.entryconfig(1, label=LANGUAGES[current_language.get()]["save_result"])
    file_menu.entryconfig(3, label=LANGUAGES[current_language.get()]["open_save_dir"])
    file_menu.entryconfig(5, label=LANGUAGES[current_language.get()]["exit"])
    detect_menu.entryconfig(0, label=LANGUAGES[current_language.get()]["run_detection"])
    detect_menu.entryconfig(1, label=LANGUAGES[current_language.get()]["generate_report"])
    detect_menu.entryconfig(2, label=LANGUAGES[current_language.get()]["compare"])
    detect_menu.entryconfig(4, label=LANGUAGES[current_language.get()]["camera"])
    detect_menu.entryconfig(5, label=LANGUAGES[current_language.get()]["video"])
    detect_menu.entryconfig(7, label=LANGUAGES[current_language.get()]["stop_camera"])
    detect_menu.entryconfig(8, label=LANGUAGES[current_language.get()]["stop_video"])
    history_menu.entryconfig(0, label=LANGUAGES[current_language.get()]["view_history"])
    history_menu.entryconfig(1, label=LANGUAGES[current_language.get()]["save_result"])

# 启动主循环
root.mainloop()