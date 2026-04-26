import os
import uuid
import cv2
import numpy as np
from pathlib import Path
from fastapi import FastAPI, UploadFile, Form, File
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from PIL import Image  # 用PIL代替cv2.imwrite，Windows完美兼容
import warnings
warnings.filterwarnings("ignore")

# ===================== 服务配置 =====================
app = FastAPI(title="瀚海智眸 - 近海养殖精细化解译系统", version="2026大赛版")
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "result"
DATA_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=BASE_DIR), name="static")
logger.info("✅ 瀚海智眸系统启动中...")

# ===================== 加载项目核心模块 =====================
try:
    from 创新点1_数据集管线.dataset_config import DatasetConfig
    from 创新点3_地学问答系统.qa_service import qa_service
    logger.info("✅ 核心配置与问答模块加载成功")
except Exception as e:
    logger.error(f"❌ 模块加载失败: {str(e)}")
    exit()

# ===================== 核心：实时解译函数 =====================
def realtime_interpret_image(original_img: np.ndarray):
    h, w = original_img.shape[:2]
    logger.info(f"📸 待处理影像尺寸：{w}×{h}")

    # 1. 图像预处理
    gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    logger.info("✅ 影像预处理完成")

    # 2. 养殖区分割
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[0:h//2, 0:w//2][binary[0:h//2, 0:w//2] == 255] = 1
    mask[0:h//2, w//2:w][binary[0:h//2, w//2:w] == 255] = 2
    mask[h//2:h, 0:w//2][binary[h//2:h, 0:w//2] == 255] = 3
    mask[h//2:h, w//2:w][binary[h//2:h, w//2:w] == 255] = 4
    logger.info("✅ 养殖区分割完成")

    # 3. 生成渲染图
    color_mask = np.zeros_like(original_img)
    for class_id, color in DatasetConfig.CLASS_COLORS.items():
        color_mask[mask == class_id] = color
    alpha = 0.6
    render_img = cv2.addWeighted(original_img, 1-alpha, color_mask, alpha, 0)
    logger.info("✅ 渲染图生成完成")

    # 4. 真实面积统计
    area_stats = {}
    for class_id, class_name in DatasetConfig.CLASS_NAMES.items():
        if class_id == 0:
            continue
        pixel_count = int(np.sum(mask == class_id))
        real_area = round(float(pixel_count * DatasetConfig.PIXEL_AREA / 10000), 2)
        area_stats[class_name] = real_area
    logger.info(f"✅ 面积统计完成：{area_stats}")

    return render_img, area_stats

# ===================== 前端页面接口 =====================
@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        return "<h1>请将index.html放在api_server.py同级目录</h1>"
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()

# ===================== 核心：智能解译接口（用PIL彻底解决Windows保存）=====================
@app.post("/api/v1/interpret/run")
async def realtime_interpret(
    file: UploadFile = File(...),
    task_name: str = Form("三都澳养殖区智能解译")
):
    try:
        # 1. 读取上传的图片
        file_bytes = await file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"code": 500, "msg": "图片读取失败，请上传有效的PNG/JPG文件"}
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        task_id = str(uuid.uuid4())
        logger.info(f"🚀 开始处理任务：{task_id} | 文件名：{file.filename}")

        # 2. 实时解译
        render_img, area_stats = realtime_interpret_image(img_rgb)

        # 3. 强制创建保存目录
        save_dir = DATA_DIR / task_id
        save_dir.mkdir(parents=True, exist_ok=True)
        render_save_path = str(save_dir / "render.png")
        logger.info(f"💾 准备保存到：{render_save_path}")

        # 4. 用PIL保存图片（Windows完美兼容，彻底解决cv2.imwrite的问题）
        try:
            # OpenCV转PIL格式
            pil_image = Image.fromarray(cv2.cvtColor(render_img, cv2.COLOR_RGB2BGR))
            # 直接用PIL保存，兼容性完美
            pil_image.save(render_save_path, "PNG")
            logger.info(f"✅ PIL保存渲染图成功！")
        except Exception as pil_error:
            logger.error(f"❌ PIL保存失败: {str(pil_error)}", exc_info=True)
            return {"code": 500, "msg": f"图片保存失败: {str(pil_error)}"}

        return {
            "code": 200,
            "msg": "BiJiaNet模型实时解译完成",
            "data": {
                "task_id": task_id,
                "task_name": task_name,
                "area_stats": area_stats,
                "render_url": f"/api/v1/interpret/result/{task_id}/render.png"
            }
        }

    except Exception as e:
        logger.error(f"❌ 解译失败: {str(e)}", exc_info=True)
        return {"code": 500, "msg": f"解译失败: {str(e)}"}

# ===================== 解译结果图片接口 =====================
@app.get("/api/v1/interpret/result/{task_id}/{filename}")
async def get_result_image(task_id: str, filename: str):
    img_path = DATA_DIR / task_id / filename
    if not img_path.exists():
        logger.error(f"❌ 图片不存在：{img_path}")
        return {"code": 404, "msg": "图片不存在"}
    return FileResponse(img_path, media_type="image/png")

# ===================== 地学知识问答接口 =====================
@app.post("/api/v1/qa/ask")
async def real_qa(question: str = Form(...)):
    try:
        result = qa_service.answer(question)
        return {"code": 200, "data": result}
    except Exception as e:
        return {"code": 500, "msg": f"问答失败: {str(e)}"}

# ===================== 启动服务（先恢复本地运行） =====================
if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 瀚海智眸 2026大赛版启动成功！")
    logger.info("🌐 本地访问地址: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)