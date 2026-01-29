from google_images_download import google_images_download
import os

# List of monuments
monuments = [
    "Burj Khalifa",
    "Chichen Itza",
    "Eiffel Tower",
    "Great Wall of China",
    "Machu Picchu",
    "Pyramids of Giza",
    "Roman Colosseum",
    "Statue of Liberty",
    "Stonehenge",
    "Taj Mahal",
    "Angel Falls Venezuela"
]

# Folder to save images
dataset_dir = "dataset"
os.makedirs(dataset_dir, exist_ok=True)

# Initialize downloader
response = google_images_download.googleimagesdownload()

# Download images for each monument
for monument in monuments:
    args = {
        "keywords": monument,
        "limit": 30,                 # number of images per monument
        "print_urls": True,
        "format": "jpg",
        "output_directory": dataset_dir,
        "image_directory": monument.replace(" ", "_"),  # save in folder named after monument
        "no_directory": False
    }
    response.download(args)