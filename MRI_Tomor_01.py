# import کتابخانه‌ها
from ultralytics import YOLO

# 1️⃣ بارگذاری مدل YOLOv8 کوچک
model = YOLO("best.pt")  # مدل کوچک، مناسب CPU

# 2️⃣ آموزش مدل روی دیتاست
model.train(
    data="datasets/brain-tumor/brain-tumor.yaml",  # مسیر فایل YAML
    epochs=1,      # تعداد epoch کمتر برای CPU
    imgsz=640,      # اندازه تصویر
    batch=2,        # اندازه batch کوچک‌تر مناسب CPU
    device=-1       # -1 یعنی CPU
)

# 3️⃣ ارزیابی روی validation set
metrics = model.val()
print(metrics)

# 4️⃣ تست روی یک تصویر نمونه
results = model.predict(
    "datasets/brain-tumor/images/val/Positive/sample.jpg",  # مسیر تصویر نمونه
    show=True
)
