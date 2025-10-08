import zipfile
filepath = r"C:\Users\aoman\Downloads\archive.zip"

with zipfile.ZipFile(filepath,'r') as data :
    data.extractall('.')
    
print("Unzipped Dataset")