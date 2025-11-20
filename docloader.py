import argparse
import os
import sys

# Mandatory FireDucks import
try:
    import fireducks.pandas as pd
except ImportError as e:
    print(f"Error: fireducks.pandas is required but not installed: {e}")
    sys.exit(1)

import dask.dataframe as dd
import numpy as np
import cv2

# Optional PDF support
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

# Supported extensions
SUPPORTED_EXTS = ['.csv', '.txt', '.xls', '.xlsx', '.ods', '.pdf']
DASK_THRESHOLD_MB = 100  # MB threshold for Dask


def __apply_image_mask(image_bytes, mask_bytes):
    """Private: Apply an image mask to an image using OpenCV."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    m_arr = np.frombuffer(mask_bytes, dtype=np.uint8)
    mask = cv2.imdecode(m_arr, cv2.IMREAD_GRAYSCALE)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    elif img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("Unsupported image format: expected 3 or 4 channels")

    img[:, :, 3] = mask
    return img


def __extract_pdf_images(file_path, output_dir="extracted_images"):
    """Private: Extract images from a PDF, applying masks."""
    if fitz is None:
        raise ImportError("PyMuPDF (fitz) is required for PDF image extraction.")
    doc = fitz.open(file_path)
    os.makedirs(output_dir, exist_ok=True)
    cnt = 0
    for p in range(doc.page_count):
        pg = doc.load_page(p)
        for i, img in enumerate(pg.get_images(full=True)):
            xref = img[0]
            b = doc.extract_image(xref)
            data = b['image']; ext = b['ext']
            out = os.path.join(output_dir, f"image_{p+1}_{i+1}.{ext}")
            if sm := b.get('smask', 0):
                m = doc.extract_image(sm)['image']
                data = __apply_image_mask(data, m)
            with open(out, 'wb') as f:
                f.write(data)
            cnt += 1
    return cnt


def __extract_pdf_tables(file_path):
    """Private: Extract tables from a PDF into a dict of DataFrames."""
    if fitz is None:
        raise ImportError("PyMuPDF (fitz) is required for PDF table extraction.")
    doc = fitz.open(file_path)
    tbls = {}
    for p in range(doc.page_count):
        pg = doc.load_page(p)
        for idx, tbl in enumerate(pg.find_tables().tables):
            key = f"page_{p}_table_{idx}"
            df_native = tbl.to_pandas()
            tbls[key] = pd.DataFrame(df_native)
    return tbls


def __load_file(file_path, sheet_name=None, skiprows=0):
    """Private: Load CSV, Excel, ODS, or PDF tables via FireDucks."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in ['.csv', '.txt']:
        return pd.read_csv(file_path, skiprows=skiprows)
    if ext in ['.xls', '.xlsx']:
        return pd.read_excel(file_path, sheet_name=sheet_name, skiprows=skiprows)
    if ext == '.ods':
        return pd.read_excel(file_path, sheet_name=sheet_name,
                             skiprows=skiprows, engine='odf')
    if ext == '.pdf':
        return __extract_pdf_tables(file_path)
    raise ValueError(f"Unsupported format: {ext}. Supported: {', '.join(SUPPORTED_EXTS)}")


def __process_file(file_path, extract_images=False, ext_img_folder="extracted_images",
                   use_dask=False, sheet_name=None, skiprows=0):
    """Private: Determine loader based on extension and options."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported format: {ext}")
    size = os.path.getsize(file_path) / (1024**2)
    if ext == '.csv' and (use_dask or size > DASK_THRESHOLD_MB):
        return dd.read_csv(file_path, skiprows=skiprows)
    df = __load_file(file_path, sheet_name=sheet_name, skiprows=skiprows)
    if extract_images and ext == '.pdf':
        n = __extract_pdf_images(file_path, ext_img_folder)
        print(f"Extracted {n} images.")
    return df


def get_data(file_path, extract_images=False, ext_img_folder="extracted_images",
             use_dask=False, sheet_name=None, skiprows=0):
    """
    Public API: Load data. Wraps the internal loader with error handling.
    """
    try:
        return __process_file(
            file_path, extract_images, ext_img_folder,
            use_dask, sheet_name, skiprows
        )
    except Exception:
        # Propagate original exception message
        raise

def pretty_display(data, n_head=5, n_mid=0, n_tail=5, n_random=0):
    """
    Nicely print DataFrames or dict of DataFrames with boundaries,
    using '|' separators and aligned columns.
    """

    def format_df(df):
        # Cast all to str
        df = df.copy()
        for c in df.columns:
            df[c] = df[c].astype(str)

        cols = list(df.columns)
        # compute max width per column
        widths = {
            c: max(len(c), *(df[c].map(len).tolist()))
            for c in cols
        }

        # header
        header = " | ".join(c.ljust(widths[c]) for c in cols)
        sep = "-+-".join("-" * widths[c] for c in cols)

        lines = [header, sep]
        # rows
        for _, row in df.iterrows():
            line = " | ".join(str(row[c]).ljust(widths[c]) for c in cols)
            lines.append(line)
        return "\n".join(lines)

    def show_df(name, df):
        sep_line = "-" * 80
        print(f"\n{sep_line}\nDataset: {name}\n{sep_line}")
        # convert Arrow-backed to pandas
        if hasattr(df, "to_pandas"):
            df = df.to_pandas()
        total = len(df)
        sections = []
        if n_head and total:
            sections.append(("HEAD", df.head(n_head)))
        if n_mid and total > n_head + n_tail:
            mid = total // 2
            sections.append(("MID", df.iloc[mid : mid + n_mid]))
        if n_tail and total:
            sections.append(("TAIL", df.tail(n_tail)))
        if n_random and total:
            sections.append(("RANDOM", df.sample(n=min(n_random, total))))

        for label, part in sections:
            print(f"\n-- {label} ({len(part)} rows) --")
            print(format_df(part))

    if isinstance(data, dict):
        for name, df in data.items():
            try:
                show_df(name, df)
            except Exception as e:
                print(f"Error displaying '{name}': {e}")
    else:
        try:
            show_df("data", data)
        except Exception as e:
            print(f"Error displaying data: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Process files via FireDucks and display prettily."
    )
    parser.add_argument('file_path', help='Path to file')
    parser.add_argument('--sheet_name', help='Sheet name')
    parser.add_argument('--skiprows', type=int, default=0,
                        help='Rows to skip')
    parser.add_argument('--extract_images', action='store_true',
                        help='Extract PDF images')
    parser.add_argument('--ext_img_folder', default='extracted_images',
                        help='Folder for PDF images')
    parser.add_argument('--use_dask', action='store_true',
                        help='Use Dask for large CSVs')
    parser.add_argument('--n_head', type=int, default=5, help='Rows from head')
    parser.add_argument('--n_mid', type=int, default=0, help='Rows from middle')
    parser.add_argument('--n_tail', type=int, default=5, help='Rows from tail')
    parser.add_argument('--n_random', type=int, default=0, help='Random sample rows')
    args = parser.parse_args()

    try:
        data = get_data(
            args.file_path,
            extract_images=args.extract_images,
            ext_img_folder=args.ext_img_folder,
            use_dask=args.use_dask,
            sheet_name=args.sheet_name,
            skiprows=args.skiprows
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    pretty_display(
        data,
        n_head=args.n_head,
        n_mid=args.n_mid,
        n_tail=args.n_tail,
        n_random=args.n_random
    )

if __name__ == '__main__':
    main()