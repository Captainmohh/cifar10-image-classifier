import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

# Define your model architecture
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Load the trained model
print("Loading model...")
model = Net()
model.load_state_dict(torch.load('cifar_net.pth', map_location='cpu'))
model.eval()
print("Model loaded successfully!")

# CIFAR-10 class names
classes = ('airplane', 'automobile', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck')

# Image transformation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def classify_image(image):
    """Classify an image using the trained model"""
    try:
        # Convert Gradio image to PIL Image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Resize to 32x32 (CIFAR-10 size) and apply transformations
        image = image.resize((32, 32))
        input_image = transform(image).unsqueeze(0)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(input_image)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        class_name = classes[predicted[0]]
        confidence_percent = confidence.item() * 100
        
        return f"Prediction: {class_name} ({confidence_percent:.1f}% confidence)"
    
    except Exception as e:
        return f"Error processing image: {str(e)}"

# Create Gradio interface
print("Creating Gradio interface...")
iface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(label="Upload Image", type="numpy"),
    outputs="text",
    title="CIFAR-10 Image Classifier",
    description="""Upload an image to classify it into one of these 10 categories: 
    airplane, automobile, bird, cat, deer, dog, frog, horse, ship, or truck.
    
    The model was trained on 32x32 pixel images from the CIFAR-10 dataset."""
)

# Launch the application
if __name__ == "__main__":
    print("Launching application...")
    iface.launch(share=False)