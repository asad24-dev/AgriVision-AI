import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from transformers import ViTImageProcessor, ViTForImageClassification
from torch.optim import AdamW
import os

# --- Configuration ---
TRAIN_DATA_DIR = "data/tomato_data_split/train"
VAL_DATA_DIR = "data/tomato_data_split/val"
MODEL_SAVE_PATH = "models/disease_classifier_vit.pth"
MODEL_NAME = 'google/vit-base-patch16-224-in21k'  # The model we get from Hugging Face

NUM_EPOCHS = 5      # ViTs fine-tune very fast
BATCH_SIZE = 16     # ViTs are bigger than ResNet, use a smaller batch size
LEARNING_RATE = 2e-5  # A smaller learning rate is standard for fine-tuning

def train_vit():
    # --- 1. Load Model Processor ---
    # Every Transformer model has a specific "processor" that prepares data for it.
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    
    # --- 2. Create Custom Datasets ---
    # We need a custom way to apply the processor to our images from the folders.
    def collate_fn(batch):
        # This function takes a batch of images and labels and prepares them for the model
        images, labels = zip(*batch)
        pixel_values = processor(images=list(images), return_tensors="pt")['pixel_values']
        return pixel_values, torch.tensor(labels)

    train_dataset = datasets.ImageFolder(root=TRAIN_DATA_DIR)
    val_dataset = datasets.ImageFolder(root=VAL_DATA_DIR)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    class_names = train_dataset.classes
    num_labels = len(class_names)
    print(f"Class Names (alphabetical order): {class_names}")

    # --- 3. Load the Pre-trained ViT Model ---
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        ignore_mismatched_sizes=True # This allows us to replace the final classification head
    )
    
    # --- 4. The Training Loop (a standard PyTorch loop) ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    print("Starting Vision Transformer fine-tuning...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_train_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(pixel_values=inputs, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        # Validation
        model.eval()
        correct_predictions = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(pixel_values=inputs)
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
                correct_predictions += (predictions == labels).sum().item()
        
        val_accuracy = correct_predictions / len(val_dataset)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {total_train_loss / len(train_loader):.4f} | Val Accuracy: {val_accuracy:.4f}")

    # --- 5. Save the Fine-tuned Model ---
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Fine-tuned ViT model saved to {MODEL_SAVE_PATH}")


if __name__ == '__main__':
    train_vit()