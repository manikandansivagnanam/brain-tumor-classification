import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from dataset import load_and_preprocess_data, IMAGE_SIZE
from model import get_all_models
from evaluate import evaluate_models, plot_all_histories

EPOCHS = 20

def main():
    print("1. Loading and preprocessing data...")
    train_ds, val_ds, test_ds, class_names = load_and_preprocess_data()
    num_classes = len(class_names)
    print(f"Classes found: {class_names}")

    print("\n2. Initializing models...")
    models_dict = get_all_models(IMAGE_SIZE, num_classes)

    print("\n3. Starting Training Loop...")
    histories = {}
    for name, model in models_dict.items():
        print(f"\n{'='*40}\nTraining {name}...\n{'='*40}")
        history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
        histories[name] = history

    print("\n4. Evaluating Models...")
    evaluate_models(models_dict, val_ds, class_names)

    print("\n5. Generating Plots...")
    plot_all_histories(histories)

if __name__ == "__main__":
    main()