# Image Similarity Grouping & Deletion Tool

A quick Gradio app that scans a folder of images, groups visually similar images using embeddings from the WD EVA02 Large v3 model, lets you preview them, and delete unwanted duplicates or near‑duplicates.

## Quick start

1. Python environment
   - Use a recent Python 3 (3.10+ recommended).
   - Install PyTorch appropriate for your OS/CUDA. If in doubt, CPU works too.

2. Install requirements
   - Create and activate a virtual environment (optional but recommended).
   - Install dependencies:
     
     pip install -r requirements.txt

3. Run the app

     python main.py

   The UI will start at http://localhost:7860 (served as 0.0.0.0 on port 7860).

## Model weights

On first run, the app attempts to download weights from the Hugging Face Hub:
SmilingWolf/wd-eva02-large-tagger-v3

If network access is unavailable and the local file is missing, the app will raise an error.

## Using the UI

1. Enter the path to your image folder.
2. Adjust the similarity threshold (higher = stricter grouping).
3. Click "Process Folder".
4. Browse the listed groups; click a row to preview the image.
5. Check the first column to mark images for deletion, then click "Delete Selected Images".

Note: Deletions are permanent. Consider backing up your images before use.

## Tips

- GPU is automatically used if available; otherwise, it falls back to CPU.
- Large images are handled by Pillow (the app disables the decompression bomb check).
- Supported formats are those readable by Pillow (e.g., JPG/PNG/WebP, etc.).
