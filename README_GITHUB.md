# Multi-Modal RT-DETR for RGB-Depth Object Detection

A PyTorch implementation of Multi-Modal RT-DETR that combines RGB and depth images for enhanced object detection performance.

## 🚀 Features

- **Multi-Modal Fusion**: Combines RGB and depth information using weighted fusion strategies
- **RT-DETR Backbone**: Built on Real-Time Detection Transformer for efficient inference
- **Class Mapping**: Intelligent mapping from custom classes to COCO pre-trained categories
- **Filtered Training**: Selective training on classes that match pre-trained model categories
- **Flexible Architecture**: Easy to extend and customize for different datasets

## 📋 Supported Classes

The model currently supports training on 7 matched classes from a 20-class dataset:
- phone → cell phone (COCO)
- plastic bottle → bottle (COCO)  
- basketball → sports ball (COCO)
- book → book (COCO)
- chair → chair (COCO)
- umbrella(closed) → umbrella (COCO)
- umbrella(open) → umbrella (COCO)

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/redyuan43/multimodal-rtdetr.git
cd multimodal-rtdetr
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
rt-detr2/
├── config/                 # Configuration files
│   ├── class_mapping.py   # Class mapping definitions
│   └── fusion_config.py   # Fusion configuration
├── data/                  # Data loading modules
│   ├── dataset.py         # Original dataset loader
│   └── filtered_dataset.py # Filtered dataset for matched classes
├── models/                # Model architectures
│   ├── multimodal_rtdetr.py # Original multi-modal model
│   └── filtered_multimodal_rtdetr.py # Filtered model
├── utils/                 # Utility functions
│   ├── loss.py           # Loss functions
│   ├── metrics.py        # Evaluation metrics
│   └── visualization.py  # Visualization tools
├── train_filtered.py     # Training script for filtered model
├── inference.py          # Inference script
└── README.md            # This file
```

## 🎯 Usage

### Training

Train the model with filtered classes:

```bash
python train_filtered.py \
    --data_root path/to/data \
    --epochs 50 \
    --batch_size 4 \
    --learning_rate 1e-4 \
    --output_dir outputs/filtered_model
```

### Training Parameters

- `--data_root`: Path to dataset root directory
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 4)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--rgb_weight`: RGB fusion weight (default: 0.7)
- `--depth_weight`: Depth fusion weight (default: 0.3)
- `--output_dir`: Output directory for models and logs

### Inference

```bash
python inference.py \
    --model_path path/to/trained/model.pth \
    --rgb_image path/to/rgb/image.jpg \
    --depth_image path/to/depth/image.jpg \
    --output_dir results/
```

## 📊 Data Format

The model expects data in the following structure:

```
data/
├── images/
│   ├── rgb/           # RGB images
│   └── depth/         # Depth images
└── labels/
    ├── labels_rgb/    # RGB labels (YOLO format)
    └── labels_depth/  # Depth labels (YOLO format)
```

## 🔧 Configuration

### Fusion Configuration

Modify `config/fusion_config.py` to adjust fusion parameters:
- Fusion weights (RGB vs Depth)
- Fusion methods (weighted_sum, replace_channel)
- Channel handling strategies

### Class Mapping

Edit `config/class_mapping.py` to customize class mappings between your dataset and COCO classes.

## 📈 Performance

The model achieves improved performance by:
- Leveraging pre-trained COCO weights for matched classes
- Intelligent multi-modal fusion of RGB and depth information
- Selective training on compatible classes for better convergence

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [RT-DETR](https://github.com/lyuwenyu/RT-DETR) for the base architecture
- [Hugging Face Transformers](https://huggingface.co/transformers/) for model implementations
- COCO dataset for pre-trained weights

## 📧 Contact

For questions and feedback, please contact: redyuan43@gmail.com

---

⭐ If you find this project helpful, please consider giving it a star!