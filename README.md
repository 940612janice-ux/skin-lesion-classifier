# 皮膚病變辨識系統 — Backend

使用 ResNet-50 進行四類皮膚病變分類（BasalCellCarcinoma、Melanoma、Nevus、SquamousCellCarcinoma）。

## 專案結構

| 目錄 | 說明 |
|------|------|
| `google_cloud_deploy/` | Google Cloud Run 部署用 Flask 應用程式 |

## Google Cloud Run（已上線）

**Demo 網址：** [https://skin-lesion-service-313273584388.asia-east1.run.app/](https://skin-lesion-service-313273584388.asia-east1.run.app/)

- 模型從 HuggingFace Hub 自動下載
- 測試圖片從 HuggingFace Hub 自動下載（100 張）
- 使用 Gunicorn + Flask，僅 CPU 推論

## 技術棧

- PyTorch / TorchVision（ResNet-50）
- Flask
- Gunicorn
- Docker（Cloud Run 部署）
- HuggingFace Hub（模型與資料集儲存）

## 本地執行

```bash
cd google_cloud_deploy
pip install -r requirements.txt
python app.py
```

服務啟動於 `http://localhost:8080`。
