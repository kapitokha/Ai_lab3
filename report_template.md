# Lab Work 3: Implementation of Multi-Object Detection

## 1. Objective

The objective of this lab work is to implement a complete multi-object detection pipeline using deep learning. The work includes dataset collection, cleaning, manual annotation, YOLOv8 model training, optimizer comparison, model evaluation, and deployment through a simple user interface.

The selected detection task is grocery shelf object detection. This task is suitable for multi-object detection because shelf images usually contain many products in the same scene, including overlapping and partially occluded objects.

## 2. Dataset Collection

The dataset was collected from Kaggle using raw grocery shelf images. The selected source was the Grocery Shelves Dataset. The dataset was not used as an already annotated object detection dataset. Instead, only the raw images were used, and all bounding-box annotations were created manually.

Four object classes were selected:

| Class ID | Class name | Description |
|---:|---|---|
| 0 | bottle | Plastic or glass bottle with visible neck or cap |
| 1 | can | Cylindrical metal can |
| 2 | box | Rectangular cardboard package |
| 3 | jar | Short glass or plastic container with lid |

The final annotated dataset contained approximately:

| Class | Number of instances |
|---|---:|
| bottle | TODO |
| can | TODO |
| box | TODO |
| jar | TODO |

## 3. Data Cleaning and Preprocessing

Before annotation, the raw images were inspected and cleaned. Low-quality, blurry, corrupted, duplicated, and irrelevant images were removed. The remaining images were renamed using a consistent naming format such as `shelf_0001.jpg`, `shelf_0002.jpg`, and so on.

All selected images were resized and padded to a consistent square resolution of 1024 × 1024 pixels before annotation. This made the annotation process more consistent and reduced problems caused by different image sizes.

## 4. Data Annotation

The dataset was annotated using Label Studio. Bounding boxes were drawn manually around every visible object belonging to one of the four selected classes. During annotation, I followed these rules:

- the bounding box should cover the full visible part of the object;
- the box should not include excessive background;
- all object instances in each image should be annotated;
- class names should remain consistent;
- objects that were too unclear or too heavily hidden were skipped.

The annotations were exported in YOLO format. In YOLO format, each label file contains normalized bounding-box coordinates in the following format:

```text
class_id x_center y_center width height
```

The dataset was organized into the following structure:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## 5. Model Training

YOLOv8 was used for object detection. The main model for optimizer comparison was YOLOv8 Nano because it is lightweight and fast. The training was performed using the Ultralytics Python package.

The following four models were trained:

| Run | Model | Optimizer | Explanation |
|---:|---|---|---|
| 1 | YOLOv8n | auto | Automatic optimizer selection by Ultralytics |
| 2 | YOLOv8n | AdamW | Adaptive optimizer with weight decay |
| 3 | YOLOv8n | SGD | Classical stochastic gradient descent optimizer |
| 4 | YOLOv8s | TODO best optimizer | Larger model trained with the best optimizer from Nano experiments |

To make the optimizer comparison fair, the same hyperparameters were used for all YOLOv8 Nano runs except the optimizer.

| Parameter | Value |
|---|---:|
| epochs | 150 |
| image size | 640 |
| batch size | 16 |
| early stopping patience | 30 |
| pretrained weights | yes |
| horizontal flip | 0.5 |
| mosaic augmentation | 1.0 |
| mixup augmentation | 0.1 |
| random seed | 42 |

## 6. Evaluation Metrics

The trained models were evaluated using precision, recall, mAP50, and mAP50-95.

Precision shows how many predicted detections were correct. Recall shows how many real objects were detected by the model. mAP50 measures detection quality at IoU threshold 0.50, while mAP50-95 is stricter because it averages performance over several IoU thresholds from 0.50 to 0.95.

## 7. Results

| Model | Optimizer | Convergence epoch | Training time | Inference time | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | auto | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| YOLOv8n | AdamW | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| YOLOv8n | SGD | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| YOLOv8s | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## 8. Analysis of Training Curves

The training curves showed how the model learned during the epochs. The box loss and classification loss were expected to decrease during training. At the same time, validation mAP was expected to increase and then stabilize.

For the YOLOv8n auto run, the training was TODO. The validation mAP reached its best value at approximately epoch TODO. This indicates that the model TODO.

For the AdamW run, the training curve was TODO. Compared with the automatic optimizer, AdamW showed TODO.

For the SGD run, the convergence was TODO. SGD usually trains more slowly, but it can sometimes generalize well. In this experiment, SGD TODO.

The YOLOv8s model was compared with YOLOv8n to evaluate the influence of model size. YOLOv8s has more parameters and can learn more complex patterns, but it is slower during training and inference. In this experiment, YOLOv8s TODO.

## 9. Best Model Selection

The best model was selected based mainly on mAP50-95, because this metric is stricter and gives a more realistic evaluation of bounding-box quality. Precision, recall, and inference time were also considered.

The best model in this experiment was TODO because it achieved the highest TODO while maintaining acceptable inference speed. The difference between optimizers was TODO significant/negligible.

## 10. Deployment

The trained models were deployed using Streamlit. The implemented interface allows the user to upload multiple images, select one of the trained models, adjust the confidence threshold, and compare the original image with the prediction result.

The interface displays bounding boxes, class names, and confidence scores for detected objects. This makes it possible to visually compare all trained models and understand how the confidence threshold affects predictions.

## 11. Conclusion

In this lab work, a complete multi-object detection pipeline was implemented. A custom dataset was prepared from raw Kaggle images, manually annotated in Label Studio, and trained using YOLOv8. Different optimizers were compared using the same training settings, and the best-performing model was selected based on validation metrics.

The experiment showed that object detection performance depends not only on the model architecture, but also on annotation quality, dataset balance, optimizer choice, and training stability. The final Streamlit interface demonstrates that the trained models can be used in a practical application for detecting multiple objects in shelf images.
