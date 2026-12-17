split_ratio = [70, 10, 20] #split ratio for [train, validation, testing] in %

junction_name = "Mcdonald_junc/"
yolowt_path = "Outputs/Model_wt/mcdonald_yolo.pt"

# junction_name = "Mcdonald_junc_new/"
# yolowt_path = "Model_wt/mcdonald_yolo_new.pt"

# junction_name = "Evansdale_data/"
# yolowt_path = "Model_wt/Evansdale_yolo.pt"

# junction_name = "MRB_data/"
# yolowt_path = "Model_wt/MRB_yolo.pt"

dataset_path = "Dataset/"+junction_name
train_dir = "Dataset/"+junction_name+"train/"
test_dir = "Dataset/"+junction_name+"test/"
valid_dir = "Dataset/"+junction_name+"valid/"