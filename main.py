import os
import glob
from pathlib import Path
import tempfile
import shutil
import hashlib
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from timm import create_model
from timm.data import resolve_data_config, create_transform
from safetensors.torch import load_file
import gradio as gr
from sklearn.metrics.pairwise import cosine_similarity
from huggingface_hub import hf_hub_download

Image.MAX_IMAGE_PIXELS = None  # Disable decompression bomb check


def pil_ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert image to RGB format."""
    if image.mode not in ["RGB", "RGBA"]:
        image = image.convert("RGBA") if "transparency" in image.info else image.convert("RGB")
    if image.mode == "RGBA":
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image)
        image = canvas.convert("RGB")
    return image


def pil_pad_square(image: Image.Image) -> Image.Image:
    """Pad image to square with white background."""
    w, h = image.size
    px = max(image.size)
    canvas = Image.new("RGB", (px, px), (255, 255, 255))
    canvas.paste(image, ((px - w) // 2, (px - h) // 2))
    return canvas


class EmbeddingExtractor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = None

    def load_model(self):
        """Load the EVA02 model without classification head."""
        if self.model is None:
            # Ensure models directory exists
            models_dir = Path("models")
            models_dir.mkdir(parents=True, exist_ok=True)

            # Preferred local filenames (optional, works even if absent)
            local_model_path = models_dir / "wd-eva02-large-tagger-v3.safetensors"
            repo_id = "SmilingWolf/wd-eva02-large-tagger-v3"
            
            print(f"Loading model from repo '{repo_id}'...")
            # Load the full model first
            full_model = create_model(f"hf-hub:{repo_id}", pretrained=False).eval()
            
            # Resolve weights path: prefer local file, otherwise download from HF
            if local_model_path.is_file():
                weights_path = str(local_model_path)
                print(f"Loading weights from local '{weights_path}' using safetensors...")
            else:
                # Try common upstream filename
                try:
                    print("Local weights not found. Downloading from Hugging Face Hub (one-time)...")
                    weights_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
                    print(f"Downloaded weights to '{weights_path}'.")
                except Exception as e:
                    # As a fallback, let user know expected local path
                    raise FileNotFoundError(
                        "Could not find local weights and failed to download from Hugging Face. "
                        "Please place the weights at 'models/wd-eva02-large-tagger-v3.safetensors' "
                        f"or ensure network access. Original error: {e}"
                    )

            print(f"Loading weights from '{weights_path}' using safetensors...")
            state_dict = load_file(weights_path)
            full_model.load_state_dict(state_dict)
            
            # Extract the model without the classification head
            # The classification head is typically the last layer (usually named 'head' or 'fc')
            # We'll use the model's forward_features method to get embeddings
            self.model = full_model
            self.model.to(self.device)
            
            self.transform = create_transform(
                **resolve_data_config(self.model.pretrained_cfg, model=self.model)
            )
            
            print(f"Model loaded on device: {self.device}")

    def prepare_image(self, image):
        """Prepare image for model input."""
        # Ensure model and transform are loaded before using
        if self.transform is None or self.model is None:
            self.load_model()
        img_input = pil_ensure_rgb(image)
        img_input = pil_pad_square(img_input)
        inputs = self.transform(img_input).unsqueeze(0)
        # RGB to BGR
        inputs = inputs[:, [2, 1, 0]]
        return inputs

    def extract_embeddings(self, images):
        """Extract embeddings from a batch of images."""
        self.load_model()
        
        with torch.inference_mode():
            if self.device.type != "cpu":
                images = images.to(self.device)
            
            # Use forward_features to get embeddings without classification head
            # This returns the feature representation before the final classification layer
            if hasattr(self.model, 'forward_features'):
                embeddings = self.model.forward_features(images)
            else:
                # Fallback: remove the last layer manually
                # Get all children except the last (classification) layer
                features = self.model.forward_head(images, pre_logits=True)
                embeddings = features
            
            # Global average pooling if needed
            if len(embeddings.shape) > 2:
                embeddings = embeddings.mean(dim=(-2, -1)) if len(embeddings.shape) == 4 else embeddings.mean(dim=1)
            
            # Move to CPU and normalize
            embeddings = embeddings.to("cpu").numpy()
            # L2 normalize for cosine similarity
            embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
            
        return embeddings


def process_folder(folder_path, batch_size=16, progress=gr.Progress()):
    """Process all images in a folder and extract embeddings."""
    extractor = EmbeddingExtractor()
    # Ensure the model is loaded once up-front to avoid repeated attempts
    try:
        extractor.load_model()
    except Exception as e:
        return None, None, f"Failed to load model: {e}"
    
    # Get all image files
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.gif"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    
    if not image_files:
        return None, None, "No images found in the specified folder!"
    
    print(f"Found {len(image_files)} images")
    
    all_embeddings = []
    valid_image_paths = []
    
    # Progress updates are best-effort; ignore if not available/callable
    try:
        progress(0, desc="Processing images...")
    except Exception:
        pass
    
    # Process in batches
    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i:i + batch_size]
        batch_images = []
        batch_paths = []
        
        for image_path in batch_files:
            try:
                image = Image.open(image_path)
                image_tensor = extractor.prepare_image(image)
                batch_images.append(image_tensor)
                batch_paths.append(image_path)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        if not batch_images:
            continue
        
        # Stack tensors into a batch
        batch_tensor = torch.cat(batch_images, dim=0)
        
        # Extract embeddings
        embeddings = extractor.extract_embeddings(batch_tensor)
        all_embeddings.append(embeddings)
        valid_image_paths.extend(batch_paths)
        
        try:
            progress((i + len(batch_files)) / len(image_files), desc=f"Processed {i + len(batch_files)}/{len(image_files)} images")
        except Exception:
            pass
    
    if not all_embeddings:
        return None, None, "Failed to process any images!"
    
    # Concatenate all embeddings
    all_embeddings = np.vstack(all_embeddings)
    
    print(f"Successfully processed {len(valid_image_paths)} images")
    print(f"Embedding shape: {all_embeddings.shape}")
    
    return valid_image_paths, all_embeddings, f"Successfully processed {len(valid_image_paths)} images!"


def group_by_similarity(image_paths, embeddings, threshold):
    """Group images by similarity threshold."""
    if embeddings is None or len(embeddings) == 0:
        return []
    
    # Calculate cosine similarity matrix
    similarity_matrix = cosine_similarity(embeddings)
    
    # Group images
    groups = []
    assigned = set()
    
    for i in range(len(image_paths)):
        if i in assigned:
            continue
        
        # Start a new group
        group = [i]
        assigned.add(i)
        
        # Find similar images
        for j in range(i + 1, len(image_paths)):
            if j in assigned:
                continue
            
            if similarity_matrix[i][j] >= threshold:
                group.append(j)
                assigned.add(j)
        
        groups.append(group)
    
    return groups


def create_gallery_data(image_paths, groups, selected_group=None):
    """Create gallery data for display (legacy gallery view).
    Kept for compatibility, not used by the new list UI.
    """
    # Ensure images returned to the Gradio Gallery are located in a safe/temp dir
    # Gradio restricts file paths to CWD or system temp dir. We copy originals to a
    # session temp cache and return those paths for display while keeping originals
    # for deletion and grouping logic.
    def _init_cache():
        if state.get("cache_dir") is None:
            state["cache_dir"] = tempfile.mkdtemp(prefix="imgcache_")
        if state.get("display_map") is None:
            state["display_map"] = {}

    def _cache_image(src_path: str) -> str:
        _init_cache()
        cache_dir = state["cache_dir"]
        display_map = state["display_map"]

        if src_path in display_map and os.path.exists(display_map[src_path]):
            # If source is newer than cached, refresh
            try:
                if os.path.getmtime(src_path) <= os.path.getmtime(display_map[src_path]):
                    return display_map[src_path]
            except Exception:
                pass

        # Build deterministic filename based on full path + mtime to avoid stale collisions
        try:
            src_mtime = os.path.getmtime(src_path)
        except Exception:
            src_mtime = 0
        h = hashlib.sha1(f"{src_path}|{src_mtime}".encode("utf-8")).hexdigest()
        ext = os.path.splitext(src_path)[1].lower() or ".jpg"
        dst_path = os.path.join(cache_dir, f"{h}{ext}")

        try:
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)
            else:
                # If exists but may be stale, attempt to recopy if source newer
                try:
                    if os.path.getmtime(src_path) > os.path.getmtime(dst_path):
                        shutil.copy2(src_path, dst_path)
                except Exception:
                    pass
        except Exception:
            # As a fallback (copy failed), return original path; may error in Gradio
            dst_path = src_path

        display_map[src_path] = dst_path
        return dst_path

    if selected_group is None or selected_group < 0 or selected_group >= len(groups):
        # Show all groups with first image from each
        gallery_images = []
        for group_idx, group in enumerate(groups):
            img_path = image_paths[group[0]]
            safe_path = _cache_image(img_path)
            gallery_images.append((safe_path, f"Group {group_idx + 1} ({len(group)} images)"))
        return gallery_images


# ---- Shared helpers for safe preview paths and metadata ----
def _init_cache():
    if state.get("cache_dir") is None:
        state["cache_dir"] = tempfile.mkdtemp(prefix="imgcache_")
    if state.get("display_map") is None:
        state["display_map"] = {}


def cache_image_for_display(src_path: str) -> str:
    """Return a safe path under system temp for a given image path."""
    _init_cache()
    cache_dir = state["cache_dir"]
    display_map = state["display_map"]

    if src_path in display_map and os.path.exists(display_map[src_path]):
        try:
            if os.path.getmtime(src_path) <= os.path.getmtime(display_map[src_path]):
                return display_map[src_path]
        except Exception:
            pass

    try:
        src_mtime = os.path.getmtime(src_path)
    except Exception:
        src_mtime = 0
    h = hashlib.sha1(f"{src_path}|{src_mtime}".encode("utf-8")).hexdigest()
    ext = os.path.splitext(src_path)[1].lower() or ".jpg"
    dst_path = os.path.join(cache_dir, f"{h}{ext}")

    try:
        if not os.path.exists(dst_path) or os.path.getmtime(src_path) > os.path.getmtime(dst_path):
            shutil.copy2(src_path, dst_path)
    except Exception:
        dst_path = src_path

    display_map[src_path] = dst_path
    return dst_path


def human_size(num_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(num_bytes)
    for u in units:
        if size < 1024.0 or u == units[-1]:
            return f"{size:.2f} {u}" if u != "B" else f"{int(size)} {u}"
        size /= 1024.0


def get_image_meta(path: str):
    """Get (width, height, size_bytes, ext) with caching."""
    meta = state.setdefault("meta_cache", {})
    m = meta.get(path)
    try:
        mtime = os.path.getmtime(path)
    except Exception:
        mtime = None
    if m and m.get("_mtime") == mtime:
        return m["w"], m["h"], m["size"], m["ext"]
    # compute
    try:
        size_bytes = os.path.getsize(path)
    except Exception:
        size_bytes = 0
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        w, h = 0, 0
    m = {"w": w, "h": h, "size": size_bytes, "ext": ext, "_mtime": mtime}
    meta[path] = m
    return w, h, size_bytes, ext


def compute_group_representative_and_sims(group_indices, embeddings):
    """Return representative global index and per-item similarities to representative."""
    sub = embeddings[group_indices]
    sim = cosine_similarity(sub)
    rep_local = int(np.argmax(sim.sum(axis=1)))
    rep_global = int(group_indices[rep_local])
    sims_to_rep = sim[rep_local].tolist()
    return rep_global, sims_to_rep


def build_group_table(group_idx: int):
    """Build table rows for a given group index.
    Returns headers, rows (list of lists).
    """
    group = state["groups"][group_idx]
    if not group:
        return ["Delete", "Similarity", "Size", "Dimensions", "Type", "Filename"], []

    rep_global, sims = compute_group_representative_and_sims(np.array(group), state["embeddings"])

    headers = ["Delete", "Similarity", "Size", "Dimensions", "Type", "Filename"]
    rows = []
    for i, global_idx in enumerate(group):
        path = state["image_paths"][global_idx]
        w, h, sz, ext = get_image_meta(path)
        size_txt = human_size(sz)
        dims_txt = f"{w}x{h}" if w and h else "?x?"
        sim_txt = "Original" if global_idx == rep_global else f"{sims[i]:.3f}"
        filename = os.path.basename(path)
        checked = global_idx in state["selected_indices"]
        rows.append([checked, sim_txt, size_txt, dims_txt, ext, filename])

    # store helper mapping for current group rows -> global indices
    state["row_to_global"] = {i: group[i] for i in range(len(group))}
    return headers, rows


def build_combined_table():
    """Build a single table that lists all multi-image groups.
    Inserts a separator row before each group. Stores a mapping from
    table row index to global image index in state["row_to_global"].
    """
    headers = ["Delete", "Similarity", "Size", "Dimensions", "Type", "Filename"]
    rows = []
    row_to_global = {}

    groups = state.get("groups") or []
    img_paths = state.get("image_paths") or []
    embeddings = state.get("embeddings")

    running_row = 0
    for gi, group in enumerate(groups):
        if len(group) <= 1:
            continue
        # Separator row
        sep_label = f"— Group {gi + 1} ({len(group)} images) —"
        rows.append([False, "", "", "", "", sep_label])
        # No mapping for separator row
        running_row += 1

        # Compute similarities to representative inside the group
        rep_global, sims = compute_group_representative_and_sims(np.array(group), embeddings)

        # Add rows for each image in the group
        for i, global_idx in enumerate(group):
            path = img_paths[global_idx]
            w, h, sz, ext = get_image_meta(path)
            size_txt = human_size(sz)
            dims_txt = f"{w}x{h}" if w and h else "?x?"
            sim_txt = "Original" if global_idx == rep_global else f"{sims[i]:.3f}"
            filename = os.path.basename(path)
            checked = global_idx in state["selected_indices"]
            rows.append([checked, sim_txt, size_txt, dims_txt, ext, filename])
            row_to_global[running_row] = global_idx
            running_row += 1

    state["row_to_global"] = row_to_global
    return headers, rows


def filter_display_group_labels():
    """Prepare dropdown labels for groups with >1 image and store mapping."""
    labels = []
    mapping = {}
    for gi, g in enumerate(state.get("groups") or []):
        if len(g) <= 1:
            continue
        label = f"Group {gi + 1} ({len(g)} images)"
        labels.append(label)
        mapping[label] = gi
    state["group_label_to_index"] = mapping
    return labels


# Global state
state = {
    "image_paths": None,
    "embeddings": None,
    "groups": None,
    "current_view": "groups",  # "groups" or "group_detail"
    "selected_group": None,
    "selected_indices": set(),
    "threshold": 0.9,
    # For safe Gallery display paths under system temp
    "cache_dir": None,
    "display_map": None,
    # Metadata cache and helpers for new list UI
    "meta_cache": {},
    "group_label_to_index": {},
    "row_to_global": {},
}


def process_folder_callback(folder_path, threshold):
    """Callback for processing folder."""
    if not folder_path or not os.path.isdir(folder_path):
        return (
            gr.update(value=[]),
            None,
            "Please provide a valid folder path!",
            gr.update(visible=False),
        )
    
    # Clean up any previous temp cache dir to avoid stale files/leaks
    try:
        old_cache = state.get("cache_dir")
        if old_cache and isinstance(old_cache, str) and os.path.isdir(old_cache):
            shutil.rmtree(old_cache, ignore_errors=True)
    except Exception:
        pass

    # Process folder
    image_paths, embeddings, message = process_folder(folder_path)
    
    if image_paths is None:
        return (
            gr.update(value=[]),
            None,
            message,
            gr.update(visible=False),
        )
    
    # Group by similarity
    groups = group_by_similarity(image_paths, embeddings, threshold)

    # Update state
    state["image_paths"] = image_paths
    state["embeddings"] = embeddings
    state["groups"] = groups
    state["current_view"] = "groups"
    state["selected_group"] = None
    state["selected_indices"] = set()
    state["threshold"] = float(threshold)
    # Reset cache so Gallery uses a fresh temp dir for a new processing session
    state["cache_dir"] = None
    state["display_map"] = None
    
    # Build combined table excluding singleton groups
    headers, rows = build_combined_table()
    table_value = gr.update(headers=headers, value=rows)
    preview_path = None
    visible_groups = sum(1 for g in groups if len(g) > 1)
    if rows:
        info_text = f"{message}\nFound {visible_groups} groups (>1 image) with similarity threshold {threshold:.2f}"
        return (
            table_value,
            preview_path,
            info_text,
            gr.update(visible=True),
        )
    else:
        info_text = f"{message}\nNo multi-image groups found at threshold {threshold:.2f}."
        return (
            gr.update(value=[]),
            None,
            info_text,
            gr.update(visible=False),
        )


def update_grouping(threshold):
    """Update grouping with new threshold (combined table UI)."""
    if state["image_paths"] is None or state["embeddings"] is None:
        return gr.update(value=[]), None, "Please process a folder first!", gr.update(visible=False)

    # Regroup with new threshold
    groups = group_by_similarity(state["image_paths"], state["embeddings"], threshold)
    state["groups"] = groups
    state["current_view"] = "groups"
    state["selected_group"] = None
    state["selected_indices"] = set()
    state["threshold"] = float(threshold)

    headers, rows = build_combined_table()
    table_value = gr.update(headers=headers, value=rows)
    visible_groups = sum(1 for g in groups if len(g) > 1)
    if rows:
        info_text = f"Found {visible_groups} groups (>1 image) with similarity threshold {threshold:.2f}"
        return table_value, None, info_text, gr.update(visible=True)
    else:
        info_text = f"No multi-image groups found at threshold {threshold:.2f}."
        return gr.update(value=[]), None, info_text, gr.update(visible=False)


def on_group_change(label):
    """Deprecated in combined UI; kept for compatibility (no-op)."""
    return gr.update(), None, ""


def on_table_select(evt: gr.SelectData):
    """Show preview for clicked row in the combined table."""
    try:
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
    except Exception:
        return None
    global_idx = state.get("row_to_global", {}).get(row)
    if global_idx is None:
        return None  # probably a separator row
    img_path = state["image_paths"][global_idx]
    return cache_image_for_display(img_path)


def on_table_change(table_data):
    """Sync checkbox column with state-selected indices for combined table."""
    # Normalize incoming table_data to list-of-lists (Gradio may pass a pandas DataFrame)
    rows = []
    try:
        # Lazy import to avoid hard dependency at module import time
        import pandas as pd  # type: ignore
    except Exception:
        pd = None  # type: ignore

    try:
        if pd is not None and isinstance(table_data, pd.DataFrame):
            rows = table_data.values.tolist()
        elif isinstance(table_data, dict):
            # Gradio sometimes sends a dict payload with 'data' key
            data_field = table_data.get("data") or table_data.get("value")
            if pd is not None and isinstance(data_field, pd.DataFrame):
                rows = data_field.values.tolist()
            elif isinstance(data_field, list):
                rows = data_field
            else:
                rows = table_data.get("rows") or []
        elif isinstance(table_data, list):
            rows = table_data
        elif table_data is None:
            rows = []
        else:
            # Best-effort: try to coerce to list
            try:
                rows = list(table_data)
            except Exception:
                rows = []
    except Exception:
        rows = []

    # Helper to robustly interpret the checkbox value
    def _to_bool(val):
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, np.integer)):
            return bool(val)
        if isinstance(val, str):
            v = val.strip().lower()
            if v in ("true", "1", "yes", "y", "on"):
                return True
            if v in ("false", "0", "no", "n", "off", ""):
                return False
        return False

    # Remove previous selections only for rows present in this payload
    row_map = state.get("row_to_global") or {}
    present_rows = set(range(len(rows))) if isinstance(rows, list) else set()
    mapped_present = {row_map[r] for r in present_rows if r in row_map}
    state["selected_indices"] -= mapped_present

    # Apply current table booleans using the row->global mapping
    for r, row in enumerate(rows or []):
        global_idx = state.get("row_to_global", {}).get(r)
        if global_idx is None:
            continue  # separator row
        try:
            if isinstance(row, dict):
                # Prefer labeled key
                raw = row.get("Delete")
                if raw is None:
                    # fallbacks some gradio payloads may use 0-based numeric keys or lowercase
                    raw = row.get(0, row.get("delete"))
                checked = _to_bool(raw)
            elif isinstance(row, (list, tuple)) and row:
                checked = _to_bool(row[0])
            else:
                checked = _to_bool(row)
        except Exception:
            checked = False
        if checked:
            state["selected_indices"].add(global_idx)
        else:
            state["selected_indices"].discard(global_idx)

    return f"Selected {len(state['selected_indices'])} image(s) for deletion."


def back_to_groups():
    """Unused in list UI; kept for compatibility."""
    return gr.update(), "", gr.update(visible=False)


def select_all_in_group(current_table, selected_label):
    """Deprecated in combined UI; kept for compatibility."""
    return gr.update(), ""


def deselect_all_in_group(current_table, selected_label):
    """Deprecated in combined UI; kept for compatibility."""
    return gr.update(value=current_table), ""


def delete_selected():
    """Delete selected images."""
    if not state["selected_indices"]:
        return (
            gr.update(),
            None,
            "No images selected for deletion!",
            gr.update(),
        )
    
    # Delete files
    deleted_count = 0
    # Copy indices to a list to iterate deterministically
    to_delete_indices = list(state["selected_indices"])
    for idx in to_delete_indices:
        try:
            img_path = state["image_paths"][idx]
            os.remove(img_path)
            deleted_count += 1
            print(f"Deleted: {img_path}")
        except Exception as e:
            print(f"Error deleting {img_path}: {e}")
        # Clean up cached display copy, if present
        try:
            display_map = state.get("display_map") or {}
            cache_dir = state.get("cache_dir")
            cached = display_map.get(img_path)
            if cached and cache_dir and os.path.commonpath([os.path.abspath(cached), os.path.abspath(cache_dir)]) == os.path.abspath(cache_dir):
                if os.path.exists(cached):
                    os.remove(cached)
                # remove from map
                display_map.pop(img_path, None)
        except Exception:
            pass
    
    # Update state - remove deleted images
    new_image_paths = []
    new_embeddings = []
    idx_mapping = {}
    new_idx = 0
    
    for old_idx, img_path in enumerate(state["image_paths"]):
        if old_idx not in state["selected_indices"]:
            new_image_paths.append(img_path)
            new_embeddings.append(state["embeddings"][old_idx])
            idx_mapping[old_idx] = new_idx
            new_idx += 1
    
    state["image_paths"] = new_image_paths
    state["embeddings"] = np.array(new_embeddings)
    state["selected_indices"] = set()
    
    # Regroup
    if len(new_image_paths) > 0:
        threshold = state.get("threshold", 0.9)
        groups = group_by_similarity(state["image_paths"], state["embeddings"], threshold)
        state["groups"] = groups
        state["current_view"] = "groups"
        # rebuild combined table
        headers, rows = build_combined_table()
        visible_groups = sum(1 for g in groups if len(g) > 1)
        if rows:
            info_text = (
                f"Deleted {deleted_count} image(s). {len(new_image_paths)} images remaining in "
                f"{visible_groups} groups (>1 image) (threshold {threshold:.2f})."
            )
            return (
                gr.update(headers=headers, value=rows),
                None,
                info_text,
                gr.update(visible=True),
            )
        else:
            state["selected_group"] = None
            info_text = (
                f"Deleted {deleted_count} image(s). {len(new_image_paths)} images remaining "
                f"but no multi-image groups at threshold {threshold:.2f}."
            )
            return (
                gr.update(value=[]),
                None,
                info_text,
                gr.update(visible=False),
            )
    else:
        state["groups"] = []
        state["selected_group"] = None
        info_text = f"Deleted {deleted_count} image(s). No images remaining."
        return (
            gr.update(value=[]),
            None,
            info_text,
            gr.update(visible=False),
        )


# Create Gradio interface
with gr.Blocks(title="Image Similarity Grouping & Deletion Tool") as app:
    gr.Markdown("# Image Similarity Grouping & Deletion Tool")
    gr.Markdown("Uses WD EVA02 Large v3 model embeddings to group similar images.")
    
    with gr.Row():
        with gr.Column(scale=3):
            folder_input = gr.Textbox(
                label="Folder Path",
                placeholder="/path/to/your/images",
                value="/path/to/your/images"
            )
        with gr.Column(scale=1):
            threshold_slider = gr.Slider(
                minimum=0.5,
                maximum=0.99,
                value=0.9,
                step=0.01,
                label="Similarity Threshold"
            )
    
    with gr.Row():
        process_btn = gr.Button("Process Folder", variant="primary")
        update_threshold_btn = gr.Button("Update Grouping")
    
    info_output = gr.Textbox(label="Status", interactive=False)

    with gr.Row():
        with gr.Column(scale=1):
            table = gr.Dataframe(
                headers=["Delete", "Similarity", "Size", "Dimensions", "Type", "Filename"],
                datatype=["bool", "str", "str", "str", "str", "str"],
                row_count=(0, "dynamic"),
                col_count=(6, "fixed"),
                wrap=True,
                interactive=True,
                label="Group Items"
            )
            delete_btn = gr.Button("🗑️ Delete Selected Images", variant="stop", visible=False)
        with gr.Column(scale=1):
            preview = gr.Image(label="Preview", interactive=False)
    
    # Event handlers
    process_btn.click(
        fn=process_folder_callback,
        inputs=[folder_input, threshold_slider],
        outputs=[table, preview, info_output, delete_btn]
    )
    
    update_threshold_btn.click(
        fn=update_grouping,
        inputs=[threshold_slider],
        outputs=[table, preview, info_output, delete_btn]
    )

    table.select(
        fn=on_table_select,
        outputs=[preview]
    )

    table.change(
        fn=on_table_change,
        inputs=[table],
        outputs=[info_output]
    )

    delete_btn.click(
        fn=delete_selected,
        outputs=[table, preview, info_output, delete_btn]
    )
    
    gr.Markdown("""
    ### Instructions:
    1. Enter the path to your image folder
    2. Adjust the similarity threshold (higher = more similar images in same group)
    3. Click "Process Folder" to analyze images
    4. All multi-image groups are listed below, separated by labeled lines
    5. Click a row to preview the image on the right
    6. Toggle the first column to mark images for deletion
    7. Click "Delete Selected Images" to permanently delete them
    """)


if __name__ == "__main__":
    app.launch(share=False, server_name="0.0.0.0", server_port=7860)
