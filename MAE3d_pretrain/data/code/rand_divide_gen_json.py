import os
import numpy as np
import json

def generate_dataset_json_corrected(all_file_dir, json_path):
    all_file_list = os.listdir(all_file_dir)

    # Ensure all filenames are in English
    for file in all_file_list:
        if not all(ord(char) < 128 for char in file):
            raise ValueError(f"Filename {file} contains non-English characters.")

    prefix_img = "teeth_img/"
    prefix_mask = "teeth_mask/"

    # Create pairs of image and mask paths
    paired_list = [{"image": prefix_img + file, "label": prefix_mask + file} for file in all_file_list]

    # Randomly divide the dataset
    np.random.shuffle(paired_list)
    train_list = paired_list[:int(len(paired_list) * 0.7)]
    val_list = paired_list[int(len(paired_list) * 0.7):int(len(paired_list) * 0.8)]
    test_list = paired_list[int(len(paired_list) * 0.8):]

    print("train: ", len(train_list))
    print("val: ", len(val_list))
    print("test: ", len(test_list))

    # Generate the JSON data
    json_dict = {"training": train_list, "validation": val_list, "testing": test_list}

    # Write the JSON data to file
    with open(json_path, "w") as f:
        json.dump(json_dict, f, indent=4)
    return "JSON file created successfully!"

# Test the function (commented out to avoid file operations in this environment)
generate_dataset_json_corrected("../teeth_img", "../teeth.json")



# import os
# import numpy as np
# import json
#
# all_file_dir = "../teeth_img"
# all_file_list = os.listdir(all_file_dir)
#
# prefix = "teeth_img/"
# all_file_list = [prefix + file for file in all_file_list]
#
# # random divide the dataset
# np.random.shuffle(all_file_list)
# train_file_list = all_file_list[:int(len(all_file_list)*0.7)]
# val_file_list = all_file_list[int(len(all_file_list)*0.7):int(len(all_file_list)*0.8)]
# test_file_list = all_file_list[int(len(all_file_list)*0.8):]
#
# print("train: ", len(train_file_list))
# print("val: ", len(val_file_list))
# print("test: ", len(test_file_list))
#
# json_path = "../teeth.json"
#
# # write the json
# with open(json_path, "w") as f:
#     new_train_list = [{"image": img} for img in train_file_list]
#     new_val_list = [{"image": img} for img in val_file_list]
#     json_dict = {"training": new_train_list, "validation": new_val_list, "testing": new_val_list}
#     json.dump(json_dict, f, indent=4)





