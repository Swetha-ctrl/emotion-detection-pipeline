import csv

def load_csv(filepath): 
    data = []
    with open(filepath,newline = '',encoding='utf-8') as f: 
        reader = csv.DictReader(f)
        for row in reader:
            text  = row['text'].strip()
            label = row['label'].strip()
            if text and label: 
                data.append((text,label))

    return data