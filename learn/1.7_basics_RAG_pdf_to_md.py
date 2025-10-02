# 1.7_basics_RAG_pdf_loading.py
# ------------------------------------------------------------
# Enhanced PDF to Markdown Conversion with PyMuPDF4LLM & Cleaning
# - Converts all PDFs in RAG_documents/ to cleaned markdown format
# - Extracts and formats tables properly (with HTML cleanup)
# - Extracts images to separate folder
# - Includes comprehensive markdown cleaning (HTML removal, formatting fixes)
# - Demonstrates advanced document processing for RAG
#
# Learning objectives:
# - How to use PyMuPDF4LLM for PDF text extraction
# - Understanding markdown conversion for LLM ingestion
# - Basic image extraction from PDFs
# - File organization for RAG document processing
# - Error handling and logging for document processing
# - Advanced markdown cleaning and post-processing
# - HTML tag removal and text formatting improvements
#
# RAG_documents/
# ├── 2024 ING Groep NV annual report.pdf
# ├── md_output/
# │   └── 2024 ING Groep NV annual report.md (2MB+)
# └── images/
#   ├── page1_img1.jpeg
#   ├── page1_img2.png
#   └── ... (79 total images)
#
# PDF → PyMuPDF4LLM → Raw Markdown → Cleaning Function → Cleaned Markdown
#
# Setup:
#   pip install -U pymupdf pymupdf4llm python-dotenv
#   export OPENAI_API_KEY="sk-..." (if using LLM later)
#
# Run:
#   cd learn
#   python 1.7_basics_RAG_pdf_to_md.py

import os
import sys
import logging
import re
from pathlib import Path
import pymupdf  # PyMuPDF for low-level PDF processing
import pymupdf4llm  # PyMuPDF4LLM for markdown conversion

# Configure logging to see what's happening at each step
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Define our working directories
RAG_DOCUMENTS_DIR = Path("RAG_documents")
OUTPUT_MD_DIR = RAG_DOCUMENTS_DIR / "md_output"
OUTPUT_IMAGES_DIR = RAG_DOCUMENTS_DIR / "images"

def create_output_directories():
    """
    Create output directories for markdown files and extracted images.

    This ensures our script has places to save the converted documents
    and extracted images without failing if directories don't exist.
    """
    logger.info("Creating output directories...")

    try:
        OUTPUT_MD_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"✓ Created markdown output directory: {OUTPUT_MD_DIR}")
        logger.info(f"✓ Created images output directory: {OUTPUT_IMAGES_DIR}")
    except Exception as e:
        logger.error(f"✗ Failed to create output directories: {e}")
        raise

def find_pdf_files():
    """
    Find all PDF files in the RAG_documents directory.

    Returns a list of PDF file paths for processing.
    """
    logger.info("Scanning for PDF files...")

    pdf_files = []
    if RAG_DOCUMENTS_DIR.exists():
        for file_path in RAG_DOCUMENTS_DIR.iterdir():
            if file_path.is_file() and file_path.suffix.lower() == '.pdf':
                pdf_files.append(file_path)
                logger.info(f"  Found PDF: {file_path.name}")

    logger.info(f"Total PDF files found: {len(pdf_files)}")
    return pdf_files

def extract_images_from_pdf(pdf_path, output_images_dir):
    """
    Extract images from a PDF file and save them to the images directory.

    Args:
        pdf_path: Path to the PDF file
        output_images_dir: Directory to save extracted images

    Returns:
        List of paths to extracted images
    """
    logger.info(f"Extracting images from: {pdf_path.name}")

    extracted_images = []

    try:
        # Open the PDF with PyMuPDF
        doc = pymupdf.open(pdf_path)

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            # Get all images on this page
            image_list = page.get_images(full=True)

            for img_index, img in enumerate(image_list):
                try:
                    # Extract the image
                    xref = img[0]  # Image reference
                    base_image = doc.extract_image(xref)

                    if base_image:
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]  # png, jpeg, etc.

                        # Create unique filename
                        image_filename = f"{pdf_path.stem}_page{page_num+1}_img{img_index+1}.{image_ext}"
                        image_path = output_images_dir / image_filename

                        # Save the image
                        with open(image_path, "wb") as image_file:
                            image_file.write(image_bytes)

                        extracted_images.append(image_path)
                        logger.info(f"  ✓ Extracted: {image_filename}")

                except Exception as e:
                    logger.warning(f"  ⚠ Failed to extract image {img_index} from page {page_num+1}: {e}")

        doc.close()
        logger.info(f"✓ Image extraction completed for {pdf_path.name}")

    except Exception as e:
        logger.error(f"✗ Failed to extract images from {pdf_path.name}: {e}")

    return extracted_images

def clean_markdown_content(md_content):
    """
    Clean and improve the quality of markdown content extracted from PDFs.

    This function addresses common issues in PDF-to-markdown conversion:
    - Removes HTML tags and entities
    - Fixes awkward line breaks and spacing
    - Standardizes header formatting
    - Cleans up table formatting
    - Removes excessive whitespace

    Args:
        md_content: Raw markdown content from PyMuPDF4LLM

    Returns:
        Cleaned markdown content
    """
    logger.info("Cleaning markdown content...")

    # Step 1: Remove HTML tags and entities
    logger.info("  Step 1: Removing HTML tags and entities...")

    # Remove common HTML tags
    md_content = re.sub(r'<br\s*/?>', '\n', md_content, flags=re.IGNORECASE)
    md_content = re.sub(r'<p\s*/?>', '', md_content, flags=re.IGNORECASE)
    md_content = re.sub(r'</p>', '\n\n', md_content, flags=re.IGNORECASE)
    md_content = re.sub(r'<[^>]+>', '', md_content)  # Remove all HTML tags

    # Remove HTML entities
    md_content = re.sub(r'&nbsp;', ' ', md_content)
    md_content = re.sub(r'&amp;', '&', md_content)
    md_content = re.sub(r'&lt;', '<', md_content)
    md_content = re.sub(r'&gt;', '>', md_content)
    md_content = re.sub(r'&quot;', '"', md_content)
    md_content = re.sub(r'&#39;', "'", md_content)

    # Step 2: Fix line breaks and spacing
    logger.info("  Step 2: Fixing line breaks and spacing...")

    # Fix awkward line breaks in sentences (but preserve intentional breaks)
    # This regex finds lines that end with lowercase letters or commas, indicating continuation
    lines = md_content.split('\n')
    cleaned_lines = []

    for i, line in enumerate(lines):
        # Skip if line is empty or contains only whitespace
        if not line.strip():
            continue

        # If this line ends with lowercase letter or comma and next line exists and starts with lowercase
        if (i < len(lines) - 1 and
            lines[i+1].strip() and
            re.search(r'[a-z,]$', line.strip()) and
            re.search(r'^[a-z]', lines[i+1].strip())):
            # Merge lines
            cleaned_lines.append(line.rstrip() + ' ' + lines[i+1].lstrip())
            # Skip the next line since we merged it
            if i < len(lines) - 2:
                i += 1  # Skip one extra line
        else:
            cleaned_lines.append(line)

    md_content = '\n'.join(cleaned_lines)

    # Step 3: Standardize header formatting
    logger.info("  Step 3: Standardizing header formatting...")

    # Fix headers that have inconsistent formatting
    # Pattern: # **Header** -> # Header
    md_content = re.sub(r'# \*\*(.*?)\*\*', r'# \1', md_content)

    # Fix headers with too many spaces or inconsistent formatting
    md_content = re.sub(r'#+\s+', lambda m: m.group(0).replace(' ', ''), md_content)

    # Step 4: Clean up table formatting
    logger.info("  Step 4: Cleaning table formatting...")

    # Remove <br> tags from table cells (they were already converted to newlines)
    md_content = re.sub(r'<br\s*/?>', '', md_content, flags=re.IGNORECASE)

    # Fix table cells that have newlines (convert to single line with spaces)
    lines = md_content.split('\n')
    in_table = False
    cleaned_lines = []

    for line in lines:
        # Check if we're entering or exiting a table
        if line.strip().startswith('|') and '---' not in line:
            if not in_table:
                in_table = True
            # Clean table row: replace newlines with spaces, remove extra spaces
            line = re.sub(r'\s*\n\s*', ' ', line)
            line = re.sub(r'\s+', ' ', line)
        elif in_table and ('---' in line or not line.strip().startswith('|')):
            in_table = False

        cleaned_lines.append(line)

    md_content = '\n'.join(cleaned_lines)

    # Step 5: Remove excessive whitespace
    logger.info("  Step 5: Removing excessive whitespace...")

    # Remove multiple consecutive blank lines (keep max 2)
    md_content = re.sub(r'\n\s*\n\s*\n+', '\n\n', md_content)

    # Remove trailing/leading whitespace from lines
    lines = md_content.split('\n')
    cleaned_lines = [line.strip() for line in lines]
    md_content = '\n'.join(cleaned_lines)

    # Remove spaces before colons in lists
    md_content = re.sub(r'^\s*-\s+', '- ', md_content, flags=re.MULTILINE)

    logger.info("✓ Markdown cleaning completed")
    logger.info(f"  Original length: {len(md_content)} characters")

    return md_content

def convert_pdf_to_markdown(pdf_path, output_md_dir):
    """
    Convert a PDF file to markdown format using PyMuPDF4LLM with cleaning.

    Args:
        pdf_path: Path to the PDF file
        output_md_dir: Directory to save the markdown file

    Returns:
        Path to the generated markdown file
    """
    logger.info(f"Converting PDF to markdown: {pdf_path.name}")

    try:
        # Step 1: Use PyMuPDF4LLM to convert PDF to markdown
        # This handles: text extraction, table formatting, multi-column layouts
        logger.info("  Step 1: Converting PDF with PyMuPDF4LLM...")
        raw_md_content = pymupdf4llm.to_markdown(str(pdf_path))

        # Step 2: Clean and improve the markdown content
        logger.info("  Step 2: Cleaning markdown content...")
        cleaned_md_content = clean_markdown_content(raw_md_content)

        # Create output filename (replace .pdf with .md)
        md_filename = f"{pdf_path.stem}_cleaned.md"
        md_path = output_md_dir / md_filename

        # Save cleaned markdown content
        md_path.write_text(cleaned_md_content, encoding='utf-8')

        logger.info(f"✓ Cleaned markdown saved: {md_filename}")
        logger.info(f"  Original length: {len(raw_md_content)} characters")
        logger.info(f"  Cleaned length: {len(cleaned_md_content)} characters")
        logger.info(f"  Lines: {len(cleaned_md_content.splitlines())}")

        return md_path

    except Exception as e:
        logger.error(f"✗ Failed to convert {pdf_path.name} to markdown: {e}")
        return None

def process_single_pdf(pdf_path):
    """
    Process a single PDF file: extract images and convert to markdown.

    Args:
        pdf_path: Path to the PDF file to process

    Returns:
        Dict with processing results
    """
    logger.info(f"{'='*60}")
    logger.info(f"Processing PDF: {pdf_path.name}")
    logger.info(f"{'='*60}")

    results = {
        'pdf_name': pdf_path.name,
        'markdown_file': None,
        'images_extracted': [],
        'success': False,
        'error': None
    }

    try:
        # Step 1: Extract images
        logger.info("Step 1: Extracting images...")
        extracted_images = extract_images_from_pdf(pdf_path, OUTPUT_IMAGES_DIR)
        results['images_extracted'] = extracted_images
        logger.info(f"  Extracted {len(extracted_images)} images")

        # Step 2: Convert to markdown
        logger.info("Step 2: Converting to markdown...")
        markdown_file = convert_pdf_to_markdown(pdf_path, OUTPUT_MD_DIR)
        results['markdown_file'] = markdown_file

        if markdown_file and markdown_file.exists():
            results['success'] = True
            logger.info(f"✓ Successfully processed {pdf_path.name}")
        else:
            results['error'] = "Markdown conversion failed"
            logger.error(f"✗ Failed to process {pdf_path.name}")

    except Exception as e:
        results['error'] = str(e)
        logger.error(f"✗ Error processing {pdf_path.name}: {e}")

    return results

def main():
    """
    Main function to process all PDF files in the RAG_documents directory.
    """
    logger.info("🚀 Starting PDF to Markdown Conversion Process")
    logger.info("=" * 70)

    # Step 1: Create output directories
    logger.info("Step 1: Setting up output directories...")
    create_output_directories()

    # Step 2: Find PDF files
    logger.info("Step 2: Discovering PDF files...")
    pdf_files = find_pdf_files()

    if not pdf_files:
        logger.warning("⚠ No PDF files found in RAG_documents directory")
        logger.info("Please place PDF files in the learn/RAG_documents/ folder")
        return

    # Step 3: Process each PDF
    logger.info("Step 3: Processing PDF files...")
    results = []

    for pdf_file in pdf_files:
        result = process_single_pdf(pdf_file)
        results.append(result)

    # Step 4: Summary
    logger.info("=" * 70)
    logger.info("📊 PROCESSING SUMMARY")
    logger.info("=" * 70)

    successful = 0
    total_images = 0

    for result in results:
        status = "✓" if result['success'] else "✗"
        logger.info(f"{status} {result['pdf_name']}")

        if result['success']:
            successful += 1
            total_images += len(result['images_extracted'])
            if result['markdown_file']:
                logger.info(f"    Cleaned Markdown: {result['markdown_file'].name}")
            if result['images_extracted']:
                logger.info(f"    Images: {len(result['images_extracted'])} extracted")

        if result['error']:
            logger.info(f"    Error: {result['error']}")

    logger.info("=" * 70)
    logger.info(f"🎯 Final Results:")
    logger.info(f"   • PDFs processed: {len(results)}")
    logger.info(f"   • Successful: {successful}")
    logger.info(f"   • Failed: {len(results) - successful}")
    logger.info(f"   • Total images extracted: {total_images}")
    logger.info(f"   • Markdown files: {OUTPUT_MD_DIR}")
    logger.info(f"   • Images directory: {OUTPUT_IMAGES_DIR}")
    logger.info("✅ PDF to Markdown conversion completed!")

if __name__ == "__main__":
    main()
