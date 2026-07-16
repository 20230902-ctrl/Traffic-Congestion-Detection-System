import sys
import cv2
import os
import csv
from collections import defaultdict
from datetime import datetime
from PyQt6 import QtWidgets, uic
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import QTimer
from ultralytics import YOLO
import torch

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class MainApp:
    def __init__(self):
        try:
            self.window = uic.loadUi("./UI/detect-statistic.ui")
            print("UI loaded")
        except Exception as e:
            print(f"UI error: {e}")
            return

        # --- Dữ liệu thống kê ---
        self.counted_ids = set()
        self.crossed_ids = set()
        self.flow_count = 0
        self.vehicle_counts = defaultdict(int)
        self.crossed_vehicle_counts = defaultdict(int)
        self.vehicle_speeds = []
        self.directions = {'left': 0, 'right': 0, 'up': 0, 'down': 0}
        self.cross_times = {}
        self.frame_count = 0
        self.last_results = None
        self.is_paused = False
        self.crossing_times = []
        self.congestion_times = []
        self.last_crossed_counts = {}

        # --- Cấu hình màu sắc Luxury ---
        self.colors = {
            'bg': '#0F1419',
            'surface': '#1A1F2E',
            'text': '#E8EAED',
            'subtext': '#9CA3AF',
            'palette': ['#4ADE80', '#FB923C', '#A78BFA', '#F87171', '#0EA5E9']
        }

        # --- Model YOLO ---
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = YOLO("epoch36.pt").to(device)
            print(f"Model loaded on {device}")
        except Exception as e:
            print(f"Model error: {e}")
            return

        self.conf_threshold = 0.4

        # --- UI Elements ---
        self.video_label = self.window.findChild(QtWidgets.QLabel, "src_video")
        self.totalVehiclesLabel = self.window.findChild(QtWidgets.QLabel, "totalVehiclesLabel")
        self.carsLabel = self.window.findChild(QtWidgets.QLabel, "carsLabel")
        self.trucksLabel = self.window.findChild(QtWidgets.QLabel, "trucksLabel")
        self.motorcycleLabel = self.window.findChild(QtWidgets.QLabel, "motorcycleLabel")
        self.busLabel = self.window.findChild(QtWidgets.QLabel, "busLabel")
        self.fpsLabel = self.window.findChild(QtWidgets.QLabel, "fpsLabel")
        self.alertLabel = self.window.findChild(QtWidgets.QLabel, "alertLabel")
        self.speedLabel = self.window.findChild(QtWidgets.QLabel, "speedLabel")
        self.directionLabel = self.window.findChild(QtWidgets.QLabel, "directionLabel")
        self.logLabel = self.window.findChild(QtWidgets.QLabel, "logLabel")

        # --- Charts Setup ---
        self.figure = Figure(figsize=(12, 10), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax1 = self.figure.add_subplot(321)
        self.ax2 = self.figure.add_subplot(322)
        self.ax3 = self.figure.add_subplot(323)
        self.ax4 = self.figure.add_subplot(324)
        self.ax5 = self.figure.add_subplot(325)

        self.statsPage = self.window.findChild(QtWidgets.QWidget, "statsPage")
        if self.statsPage:
            layout = QtWidgets.QVBoxLayout(self.statsPage)
            layout.addWidget(self.canvas)

        # --- Video Path ---
        self.video_path = r"C:\Users\Admin\Downloads\7810865191258.mp4"
        if not os.path.exists(self.video_path):
            self.video_path = "./Test/test.mkv"
        self.cap = cv2.VideoCapture(self.video_path)
        self.is_webcam = False

        self.line_y = 350
        self.line_x_start = 20
        self.line_x_end = 810

        # --- UI Logic ---
        self.stackedWidget = self.window.findChild(QtWidgets.QStackedWidget, "stackedWidget")
        if self.stackedWidget:
            self.window.findChild(QtWidgets.QPushButton, "pushButton").clicked.connect(
                lambda: self.stackedWidget.setCurrentIndex(0))
            self.window.findChild(QtWidgets.QPushButton, "pushButton_2").clicked.connect(
                lambda: self.stackedWidget.setCurrentIndex(1))

        buttons = {
            "exportButton": self.export_data,
            "settingsButton": self.open_settings,
            "webcamButton": self.toggle_webcam,
            "resetButton": self.reset_counters,
            "lineAdjustButton": self.adjust_line,
            "pauseButton": self.toggle_pause,
            "ffButton": self.fast_forward,
            "rewindButton": self.rewind
        }
        for btn_name, func in buttons.items():
            btn = self.window.findChild(QtWidgets.QPushButton, btn_name)
            if btn: btn.clicked.connect(func)

        # --- Timers ---
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(25)

        # Timer riêng cho biểu đồ để không làm lag video (Cập nhật mỗi 2 giây)
        self.chart_timer = QTimer()
        self.chart_timer.timeout.connect(self.refresh_charts)
        self.chart_timer.start(2000)

    def map_class_name(self, class_name):
        mapping = {'motorbike': 'motorcycle', 'bike': 'motorcycle', 'car': 'car', 'truck': 'truck', 'bus': 'bus'}
        return mapping.get(class_name, class_name)

    def is_crossing_line(self, obj_id, box_bottom_y):
        prev_bottom_y = getattr(self, f'prev_bottom_y_{obj_id}', box_bottom_y)
        buffer = 5
        if prev_bottom_y < self.line_y - buffer and box_bottom_y >= self.line_y + buffer:
            if obj_id not in self.crossed_ids:
                self.crossed_ids.add(obj_id)
                setattr(self, f'prev_bottom_y_{obj_id}', box_bottom_y)
                return True
        setattr(self, f'prev_bottom_y_{obj_id}', box_bottom_y)
        return False

    def detect_direction(self, obj_id, center_x, center_y):
        prev_x = getattr(self, f'prev_x_{obj_id}', center_x)
        prev_y = getattr(self, f'prev_y_{obj_id}', center_y)
        dx, dy = center_x - prev_x, center_y - prev_y
        setattr(self, f'prev_x_{obj_id}', center_x)
        setattr(self, f'prev_y_{obj_id}', center_y)
        if abs(dx) > abs(dy): return 'right' if dx > 0 else 'left'
        return 'down' if dy > 0 else 'up'

    def update_frame(self):
        if self.is_paused: return
        try:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return

            frame = cv2.resize(frame, (831, 591))
            self.frame_count += 1

            if self.frame_count % 3 == 0:
                results = self.model.track(frame, persist=True, conf=self.conf_threshold, verbose=False)[0]
                if results and results.boxes is not None and results.boxes.id is not None:
                    self.last_results = results
                    ids = results.boxes.id.int().cpu().tolist()
                    boxes = results.boxes.xyxy.cpu().numpy()
                    classes = results.boxes.cls.int().cpu().tolist()

                    self.congestion_times.append((datetime.now(), len(ids)))
                    if len(self.congestion_times) > 50: self.congestion_times.pop(0)

                    for obj_id, box, cls in zip(ids, boxes, classes):
                        class_name = self.map_class_name(results.names[cls])
                        if obj_id not in self.counted_ids:
                            self.counted_ids.add(obj_id)
                            self.vehicle_counts[class_name] += 1

                        center_x, center_y = (box[0]+box[2])/2, (box[1]+box[3])/2
                        direction = self.detect_direction(obj_id, center_x, center_y)

                        if self.is_crossing_line(obj_id, box[3]):
                            self.flow_count += 1
                            self.crossed_vehicle_counts[class_name] += 1
                            if obj_id in self.cross_times:
                                time_diff = (datetime.now() - self.cross_times[obj_id]).total_seconds()
                                speed = (10 / time_diff) * 3.6 if time_diff > 0 else 0
                                self.vehicle_speeds.append(speed)
                            self.directions[direction] += 1
                            self.cross_times[obj_id] = datetime.now()

            # Logic lưu flow mỗi 10s cho biểu đồ ax3
            if self.frame_count % 120 == 0: # Khoảng 10s
                new_crossings = {k: self.crossed_vehicle_counts[k] - self.last_crossed_counts.get(k, 0) for k in self.crossed_vehicle_counts}
                self.crossing_times.append((datetime.now(), new_crossings))
                if len(self.crossing_times) > 20: self.crossing_times.pop(0)
                self.last_crossed_counts = self.crossed_vehicle_counts.copy()

            if self.last_results:
                frame = self.last_results.plot()

            cv2.line(frame, (self.line_x_start, self.line_y), (self.line_x_end, self.line_y), (0, 255, 0), 2)
            self.update_ui_labels()

            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            qt_img = QImage(rgb_image.data, w, h, ch*w, QImage.Format.Format_RGB888)
            self.video_label.setPixmap(QPixmap.fromImage(qt_img))
        except Exception as e:
            print(f"Frame error: {e}")

    def update_ui_labels(self):
        total = len(self.counted_ids)
        avg_speed = sum(self.vehicle_speeds) / len(self.vehicle_speeds) if self.vehicle_speeds else 0
        if self.totalVehiclesLabel: self.totalVehiclesLabel.setText(f"🚗 Total: {total}")
        if self.carsLabel: self.carsLabel.setText(f"🚙 Cars: {self.vehicle_counts.get('car', 0)}")
        if self.trucksLabel: self.trucksLabel.setText(f"🚛 Trucks: {self.vehicle_counts.get('truck', 0)}")
        if self.motorcycleLabel: self.motorcycleLabel.setText(f"🏍️ Motorcycles: {self.vehicle_counts.get('motorcycle', 0)}")
        if self.busLabel: self.busLabel.setText(f"🚌 Buses: {self.vehicle_counts.get('bus', 0)}")
        if self.speedLabel: self.speedLabel.setText(f"🏎️ Avg Speed: {avg_speed:.1f} km/h")
        if self.alertLabel: self.alertLabel.setText("🚨 High Traffic!" if len(self.last_results.boxes.id) > 10 else "✅ Normal") if self.last_results else None

    def format_ax(self, ax):
        ax.set_facecolor(self.colors['surface'])
        ax.tick_params(colors=self.colors['subtext'], labelsize=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.grid(True, axis='y', linestyle='--', alpha=0.05)

    def refresh_charts(self):
        if self.is_paused or not self.vehicle_counts: return
        self.figure.set_facecolor(self.colors['bg'])
        categories = ['Cars', 'Trucks', 'Motos', 'Buses']
        values = [self.vehicle_counts.get('car', 0), self.vehicle_counts.get('truck', 0), self.vehicle_counts.get('motorcycle', 0), self.vehicle_counts.get('bus', 0)]

        # Ax1: Bar Chart
        self.ax1.clear()
        self.ax1.bar(categories, values, color=self.colors['palette'], width=0.6)
        self.ax1.set_title("TỔNG PHƯƠNG TIỆN", fontsize=10, fontweight='bold', color=self.colors['subtext'])
        self.format_ax(self.ax1)

        # Ax2: Donut Chart
        self.ax2.clear()
        if sum(values) > 0:
            self.ax2.pie(values, autopct='%1.1f%%', colors=self.colors['palette'], startangle=140, wedgeprops=dict(width=0.4, edgecolor=self.colors['bg']))
        self.ax2.set_title("TỶ LỆ %", fontsize=10, fontweight='bold', color=self.colors['subtext'])

        # Ax3: Flow Area Chart
        self.ax3.clear()
        if self.crossing_times:
            times = [t for t, _ in self.crossing_times]
            flow = [sum(c.values()) for _, c in self.crossing_times]
            self.ax3.fill_between(times, flow, color=self.colors['palette'][0], alpha=0.2)
            self.ax3.plot(times, flow, color=self.colors['palette'][0], linewidth=2)
            self.format_ax(self.ax3)
            self.ax3.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%H:%M'))

        # Ax4: Speed Histogram
        self.ax4.clear()
        if self.vehicle_speeds:
            self.ax4.hist(self.vehicle_speeds, bins=10, color=self.colors['palette'][2], alpha=0.7)
            self.format_ax(self.ax4)
            self.ax4.set_title("PHÂN BỔ TỐC ĐỘ", fontsize=10, fontweight='bold', color=self.colors['subtext'])

        # Ax5: Congestion Chart
        self.ax5.clear()
        if self.congestion_times:
            t_cong = [t for t, _ in self.congestion_times[-20:]]
            v_cong = [v for _, v in self.congestion_times[-20:]]
            self.ax5.fill_between(t_cong, v_cong, color=self.colors['palette'][4], alpha=0.3)
            self.ax5.plot(t_cong, v_cong, color=self.colors['palette'][4], linewidth=2)
            self.format_ax(self.ax5)
            self.ax5.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%H:%M:%S'))

        self.figure.tight_layout()
        self.canvas.draw()

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        btn = self.window.findChild(QtWidgets.QPushButton, "pauseButton")
        if btn: btn.setText("Play" if self.is_paused else "Pause")

    def fast_forward(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.cap.get(cv2.CAP_PROP_POS_FRAMES) + 10)

    def rewind(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, self.cap.get(cv2.CAP_PROP_POS_FRAMES) - 10))

    def reset_counters(self):
        self.counted_ids.clear(); self.crossed_ids.clear(); self.flow_count = 0
        self.vehicle_counts.clear(); self.crossed_vehicle_counts.clear(); self.vehicle_speeds.clear()
        self.directions = {'left': 0, 'right': 0, 'up': 0, 'down': 0}; self.crossing_times.clear(); self.congestion_times.clear()
        QtWidgets.QMessageBox.information(self.window, "Reset", "All data cleared.")

    def adjust_line(self):
        y, ok = QtWidgets.QInputDialog.getInt(self.window, "Adjust Line", "Y (0-591):", self.line_y, 0, 591)
        if ok: self.line_y = y

    def export_data(self):
        try:
            from openpyxl import Workbook
            wb = Workbook(); ws = wb.active; ws.title = "Traffic Stats"
            ws.append(["Total", "Cars", "Trucks", "Motorcycles", "Buses", "Crossings"])
            ws.append([len(self.counted_ids), self.vehicle_counts.get('car', 0), self.vehicle_counts.get('truck', 0), self.vehicle_counts.get('motorcycle', 0), self.vehicle_counts.get('bus', 0), self.flow_count])
            wb.save("traffic_stats.xlsx")
            QtWidgets.QMessageBox.information(self.window, "Exported", "Data saved to traffic_stats.xlsx")
        except:
            with open("traffic_stats.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Total", "Cars", "Trucks", "Motorcycles", "Buses", "Crossings"])
                writer.writerow([len(self.counted_ids), self.vehicle_counts.get('car', 0), self.vehicle_counts.get('truck', 0), self.vehicle_counts.get('motorcycle', 0), self.vehicle_counts.get('bus', 0), self.flow_count])
            QtWidgets.QMessageBox.information(self.window, "Exported", "Data saved to traffic_stats.csv")

    def open_settings(self):
        dialog = QtWidgets.QDialog(self.window)
        dialog.setWindowTitle("Settings")
        layout = QtWidgets.QVBoxLayout()
        spin = QtWidgets.QDoubleSpinBox()
        spin.setValue(self.conf_threshold)
        spin.valueChanged.connect(lambda v: setattr(self, 'conf_threshold', v))
        layout.addWidget(QtWidgets.QLabel("Confidence Threshold:"))
        layout.addWidget(spin)
        btn = QtWidgets.QPushButton("Close")
        btn.clicked.connect(dialog.accept)
        layout.addWidget(btn)
        dialog.setLayout(layout)
        dialog.exec()

    def toggle_webcam(self):
        self.cap.release()
        self.is_webcam = not self.is_webcam
        self.cap = cv2.VideoCapture(0 if self.is_webcam else self.video_path)

    def show(self):
        self.window.show()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    main = MainApp()
    main.show()
    sys.exit(app.exec())