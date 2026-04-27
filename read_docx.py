import docx
import os

def read_docx(file_path):
    doc = docx.Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    return '\n'.join(full_text)

if __name__ == "__main__":
    file_path = r"c:\Users\ganym\Downloads\uci\Deep Learning Template.docx"
    output_path = r"c:\Users\ganym\Downloads\uci\docx_content.txt"
    if os.path.exists(file_path):
        text = read_docx(file_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"Content written to {output_path}")
    else:
        print(f"File not found: {file_path}")
