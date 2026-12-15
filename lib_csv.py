# slop
def load_csv(filename:str) -> list[tuple[list[float],list[float]]]:
    data = []
    with open(filename, 'r') as file:
        lines = file.readlines()
        
        if "label" in lines[0].lower():
            lines = lines[1:]
            
        for line in lines:
            values = line.strip().split(',')
            if not values[0]:
                continue
                
            digit = int(values[0])
            target_vector = [0.0] * 10
            target_vector[digit] = 1.0
            
            input_vector = []
            for pixel in values[1:]:
                input_vector.append(float(pixel) / 255.0)
                
            data.append((input_vector, target_vector))
            
    return data
 
 
 
# slop
def write_csv(filename:str, rows:list[list[int|float|str]]) -> None:
    """Write a list of rows to a CSV file. Each row is a list of numbers/strings."""
    with open(filename, 'w') as file:
        for row in rows:
            line = ','.join(str(value) for value in row)
            file.write(line + '\n')
