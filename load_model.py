import torch

# Load the model on CPU
#model_weights = torch.load(
 #   "C:/Projects/Speech-Emotion-Recognition/Speech-Emotion-Recognition-on-RAVDESS-Dataset-main/emotion_model.pth",
  #  map_location=torch.device('cpu')
#)

model_weights = torch.load(
    "C:/Projects/Speech-Emotion-Recognition/Speech-Emotion-Recognition-on-RAVDESS-Dataset-main/best_emotion_model.pth",
    map_location=torch.device('cpu')
)

print(model_weights.keys())  # Optional: See what's inside
