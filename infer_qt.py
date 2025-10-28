import json
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from PyQt5 import QtCore, QtGui, QtWidgets


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 3),  # default for RPS; will be rebuilt if mapping differs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class InferenceEngine:
    def __init__(self, project_root: Path, image_size: int = 224) -> None:
        self.project_root = project_root.resolve()
        self.checkpoint_dir = self.project_root / "checkpoints"
        self.default_weights = self.checkpoint_dir / "best_model.pt"
        self.mapping_file = self.checkpoint_dir / "class_to_idx.json"
        self.image_size = image_size
        self.device = get_device()

        self.idx_to_class: Dict[int, str] = {}
        self.model: Optional[nn.Module] = None
        self.current_weight_path: Optional[Path] = None
        self.tf = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self._load_mapping()
        self._build_model()
        if self.default_weights.exists():
            self.load_weights(self.default_weights)

    def _load_mapping(self) -> None:
        if not self.mapping_file.exists():
            raise FileNotFoundError(f"Class mapping not found: {self.mapping_file}")
        with open(self.mapping_file, "r", encoding="utf-8") as f:
            class_to_idx: Dict[str, int] = json.load(f)
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}

    def _build_model(self) -> None:
        num_classes = len(self.idx_to_class)
        self.model = SimpleCNN(num_classes=num_classes)
        # adjust final layer if needed
        if isinstance(self.model.classifier[-1], nn.Linear) and self.model.classifier[-1].out_features != num_classes:
            in_f = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Linear(in_f, num_classes)
        self.model.to(self.device).eval()

    def load_weights(self, weight_path: Path) -> None:
        state = torch.load(weight_path, map_location="cpu")
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        if not isinstance(state, dict):
            raise RuntimeError("Unsupported checkpoint format")
        assert self.model is not None
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.current_weight_path = weight_path

    @torch.no_grad()
    def predict_image(self, img_pil: Image.Image) -> Tuple[str, float]:
        assert self.model is not None
        img = self.tf(img_pil.convert("RGB"))
        img = img.unsqueeze(0).to(self.device)
        logits = self.model(img)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        conf, pred_idx = torch.max(probs, dim=0)
        label = self.idx_to_class[int(pred_idx.item())]
        return label, float(conf.item())

    @torch.no_grad()
    def predict_bgr_frame(self, frame_bgr: np.ndarray) -> Tuple[str, float]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        return self.predict_image(pil)


class InferenceWindow(QtWidgets.QMainWindow):
    def __init__(self, engine: InferenceEngine) -> None:
        super().__init__()
        self.engine = engine
        self.setWindowTitle("RPS Inference (Qt)")
        self.resize(1000, 680)  # 

        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        vbox = QtWidgets.QVBoxLayout(central)

        # Top bar
        top = QtWidgets.QHBoxLayout()
        vbox.addLayout(top)

        self.device_label = QtWidgets.QLabel(f"Device: {self.engine.device}")
        top.addWidget(self.device_label)

        self.model_label = QtWidgets.QLabel(self._model_name_text())
        self.model_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        top.addWidget(self.model_label)

        btn_select_model = QtWidgets.QPushButton("选择模型")
        btn_select_model.clicked.connect(self.on_select_model)
        top.addWidget(btn_select_model)

        btn_select_image = QtWidgets.QPushButton("选择图片并预测")
        btn_select_image.clicked.connect(self.on_select_image)
        top.addWidget(btn_select_image)

        self.result_label = QtWidgets.QLabel("预测结果: -")
        top.addWidget(self.result_label)
        top.addStretch(1)

        # Split view
        split = QtWidgets.QSplitter()
        vbox.addWidget(split, 1)

        # Left: image preview
        left_widget = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_widget)
        left_layout.addWidget(QtWidgets.QLabel("图片预览"))
        self.image_view = QtWidgets.QLabel()
        self.image_view.setAlignment(QtCore.Qt.AlignCenter)
        self.image_view.setMinimumSize(400, 400)
        self.image_view.setStyleSheet("background: #202020; color: #ddd;")
        left_layout.addWidget(self.image_view, 1)
        split.addWidget(left_widget)

        # Right: webcam
        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        header = QtWidgets.QHBoxLayout()
        right_layout.addLayout(header)
        header.addWidget(QtWidgets.QLabel("摄像头实时推理"))
        self.btn_start = QtWidgets.QPushButton("开始")
        self.btn_start.clicked.connect(self.start_camera)
        header.addWidget(self.btn_start)
        self.btn_stop = QtWidgets.QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_camera)
        header.addWidget(self.btn_stop)
        self.chk_mirror = QtWidgets.QCheckBox("镜像")
        self.chk_mirror.stateChanged.connect(self.on_toggle_mirror)
        header.addWidget(self.chk_mirror)
        header.addStretch(1)

        self.video_view = QtWidgets.QLabel()
        self.video_view.setAlignment(QtCore.Qt.AlignCenter)
        self.video_view.setMinimumSize(400, 400)
        self.video_view.setStyleSheet("background: #202020; color: #ddd;")
        right_layout.addWidget(self.video_view, 1)
        split.addWidget(right_widget)

        # Camera state
        self.cap: Optional[cv2.VideoCapture] = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_timer)
        self.mirror = False

    def _model_name_text(self) -> str:
        p = self.engine.current_weight_path
        return f"模型: {p.name if p else '(未加载，若存在将使用默认best_model.pt)'}"

    def on_select_model(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择模型权重", str(self.engine.project_root), "PyTorch Weights (*.pt *.pth);;All Files (*)")
        if not path:
            return
        try:
            self.engine.load_weights(Path(path))
            self.model_label.setText(self._model_name_text())
            QtWidgets.QMessageBox.information(self, "成功", "模型加载完成")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", f"加载模型失败:\n{e}")

    def on_select_image(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择图片", str(self.engine.project_root), "Images (*.png *.jpg *.jpeg *.bmp);;All Files (*)")
        if not path:
            return
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", f"无法打开图片:\n{e}")
            return

        # preview
        self._set_image_preview(pil)

        try:
            label, conf = self.engine.predict_image(pil)
            self.result_label.setText(f"预测结果: {label}  置信度: {conf:.2f}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "错误", f"推理失败:\n{e}")

    def start_camera(self) -> None:
        if self.cap is not None:
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            QtWidgets.QMessageBox.critical(self, "错误", "无法打开摄像头")
            return
        self.cap = cap
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.timer.start(30)

    def stop_camera(self) -> None:
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def on_toggle_mirror(self, _state: int) -> None:
        self.mirror = self.chk_mirror.isChecked()

    def _on_timer(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            return
        if self.mirror:
            frame = cv2.flip(frame, 1)
        try:
            label, conf = self.engine.predict_bgr_frame(frame)
            text = f"{label}: {conf:.2f}"
        except Exception:
            text = "推理错误"
        vis = frame.copy()
        cv2.putText(vis, text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 0), 3, cv2.LINE_AA)
        self._set_video_frame(vis)

    def _set_image_preview(self, pil: Image.Image) -> None:
        qimg = self._pil_to_qimage(pil)
        pix = QtGui.QPixmap.fromImage(qimg)
        pix = pix.scaled(self.image_view.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.image_view.setPixmap(pix)

    def _set_video_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        pix = pix.scaled(self.video_view.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_view.setPixmap(pix)

    @staticmethod
    def _pil_to_qimage(pil: Image.Image) -> QtGui.QImage:
        rgb = pil.convert("RGB")
        arr = np.array(rgb)
        h, w, ch = arr.shape
        bytes_per_line = ch * w
        return QtGui.QImage(arr.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # type: ignore[override]
        self.stop_camera()
        super().closeEvent(event)


def main() -> None:
    project_root = Path(__file__).parent
    engine = InferenceEngine(project_root=project_root, image_size=224)
    app = QtWidgets.QApplication(sys.argv)
    win = InferenceWindow(engine)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()


