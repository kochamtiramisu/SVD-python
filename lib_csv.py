# slop
def load_csv(filename):
    data = []
    with open(filename, 'r') as file:
        lines = file.readlines()
        
        if "label" in lines[0].lower():
            lines = lines[1:]
            
        for line in lines:
            values = line.strip().split(',')
            if not values[0]:
                continue
                
            # 1. Label (First column) -> One-Hot Vector
            digit = int(values[0])
            target_vector = []
            for i in range(10):
                if i == digit:
                    target_vector.append([1.0])
                else:
                    target_vector.append([0.0])
            
            # 2. Pixels (Remaining columns) -> Normalized Column Vector
            input_vector = []
            for pixel in values[1:]:
                normalized_pixel = float(pixel) / 255.0
                input_vector.append([normalized_pixel])
                
            data.append((input_vector, target_vector))
            
    return data
 
# TODO: write_csv()
