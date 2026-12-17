import os
import cv2
import glob
import torch
import shutil
import random
import numpy as np
from ultralytics import YOLO
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from sklearn.metrics import f1_score, precision_score, recall_score
from scipy.ndimage import binary_dilation
from scipy.spatial.distance import directed_hausdorff
from definitions import yolowt_path, dataset_path, split_ratio, train_dir, valid_dir, test_dir


def detected_boxes(detection_result, threshold):
    boxes = []
    for result in detection_result:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes.append(np.array([x1, y1, x2, y2]))
    return boxes

# def detected_boxes(detection_result, threshold):
#     boxes = []
#     for result in detection_result:
#         for box in result.boxes:
#             x1, y1, x2, y2 = map(int, box.xyxy[0])
#             confidence = box.conf
#             if confidence.item()>threshold:
#                 boxes.append(np.array([x1, y1, x2, y2]))
#     return boxes


def real_detected_boxes(detection_result, threshold):
    boxes = []
    # for result in detection_result:
    #     for box in result.boxes:
    #         x1, y1, x2, y2 = map(int, box.xyxy[0])
    #         boxes.append(np.array([x1, y1, x2, y2]))
    vehicle_classes = {2, 3, 5, 7}
    for result in detection_result:
        for box in result.boxes:
            class_id = int(box.cls)
            if class_id in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])  # Convert bounding box to integers
                boxes.append(np.array([x1, y1, x2, y2]))

                # conf = float(box.conf)

                # Draw bounding box
                # cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # label = f"{model.names[class_id]}: {conf:.2f}"
                # cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return boxes


def dice_similarity_coefficient(y_true, y_predicted, axis=(2,3), epsilon=0.00001):
    dice_numerator = 2. * torch.sum(y_true * y_predicted, dim=axis) + epsilon
    dice_denominator = torch.sum(y_true, dim=axis) + torch.sum(y_predicted, dim=axis) + epsilon
    dice_coefficient = torch.mean((dice_numerator)/(dice_denominator))
    return dice_coefficient

def dsc_loss(y_true, y_predicted, axis=(2,3), epsilon=0.00001):
    return -dice_similarity_coefficient(y_true, y_predicted, axis, epsilon)


def calculate_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)

    iou_score = np.sum(intersection)/np.sum(union)

    return iou_score

def calculate_f1_score(ground_truth, predicted):
    return f1_score(ground_truth.flatten(), predicted.flatten())

def calculate_precision(ground_truth, predicted):
    return precision_score(ground_truth, predicted, average='micro', zero_division=0)

def calculate_recall (ground_truth, predicted):
    return recall_score(ground_truth, predicted, average='micro', zero_division=0)

def calculate_specificity(ground_truth, predicted):
    TN = np.sum((ground_truth == 0) & (predicted == 0))
    FP = np.sum((ground_truth == 0) & (predicted == 1))

    total_negatives = TN + FP

    if total_negatives == 0:
        return 0.0  # Avoid division by zero

    specificity = TN / total_negatives
    return specificity


def calculate_sensitivity(actual_mask, predicted_mask):
    TP = np.sum(np.logical_and(actual_mask, predicted_mask))  # Correctly detected pixels
    FN = np.sum(np.logical_and(actual_mask, np.logical_not(predicted_mask)))  # Missed object pixels

    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    return sensitivity


def extract_boundary(binary_image, boundary_thickness=1):
    dilated = binary_dilation(binary_image, iterations=boundary_thickness)
    boundary = dilated ^ binary_image
    return boundary


def hausdorff_distance(binary_image1, binary_image2):
    coords1 = np.column_stack(np.where(binary_image1 > 0))
    coords2 = np.column_stack(np.where(binary_image2 > 0))

    forward_hausdorff = directed_hausdorff(coords1, coords2)[0]
    backward_hausdorff = directed_hausdorff(coords2, coords1)[0]

    return max(forward_hausdorff, backward_hausdorff)


def boundary_iou(ground_truth, predicted, boundary_thickness=1):
    gt_boundary = extract_boundary(ground_truth, boundary_thickness=boundary_thickness)
    pred_boundary = extract_boundary(predicted, boundary_thickness=boundary_thickness)

    intersection = np.sum(gt_boundary & pred_boundary)
    union = np.sum(gt_boundary | pred_boundary)

    if union == 0:
        return 0.0  # Avoid division by zero if both boundaries are empty

    boundary_iou_score = intersection / union
    return boundary_iou_score


def gt_filter(image):
    empty = np.zeros(image.shape)
    empty[image == [0, 0, 142]] = 1
    empty[image == [0, 0, 70]] = 1
    empty[image == [0, 60, 100]] = 1

    return empty[:, :, 0]

class ImageDataset(Dataset):
    def __init__(self, ip_root, gt_root, ip_size=640):
        self.img_size = (ip_size, ip_size)
        self.transform = transforms.Compose([transforms.ToTensor()])
        self.ip_files = sorted(glob.glob(ip_root+"/*.*"))
        self.gt_files = sorted(glob.glob(gt_root + "/*.*"))
        self.yolo_model = YOLO(yolowt_path)
        self.conf = 0.71
        # self.ip_files = ip_root
        # self.gt_files = gt_root

    def __getitem__(self, item):
        ip_img = cv2.imread(self.ip_files[item % len(self.ip_files)])
        ip_resized = cv2.resize(ip_img, self.img_size, interpolation=cv2.INTER_LINEAR)
        # ip_cvt = cv2.cvtColor(ip_resized, cv2.COLOR_BGR2RGB).astype('float32')
        ip = np.moveaxis(ip_resized, -1, 0).astype('float32')
        ip_tensor = torch.from_numpy(ip)

        detect_result = self.yolo_model.predict(ip_resized, verbose=False)
        boxes = torch.from_numpy(np.array(detected_boxes(detect_result, self.conf)).astype('float32')).unsqueeze(1)

        gt_img = cv2.imread(self.gt_files[item % len(self.gt_files)])
        gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
        gt_resized = cv2.resize(gt_img, self.img_size, interpolation=cv2.INTER_NEAREST)
        gt1 = np.expand_dims(np.array(gt_filter(gt_resized), dtype=np.float32), axis=0)
        gt1_tensor = torch.from_numpy(gt1)

        # gt0 = 1 - gt1
        # gt = torch.from_numpy(np.concatenate((gt0, gt1), axis=0))
        dict = {"Image": ip_tensor, "GroundTruth": gt1_tensor, "boxes": boxes}
        return dict

    def __len__(self):
        return len(self.ip_files)


class ImageDatasetComp(Dataset):
    def __init__(self, ip_root, gt_root, ip_size=640):
        self.img_size = (ip_size, ip_size)
        self.transform = transforms.Compose([transforms.ToTensor()])
        self.ip_files = sorted(glob.glob(ip_root+"/*.*"))
        self.gt_files = sorted(glob.glob(gt_root + "/*.*"))
        self.yolo_model = YOLO(yolowt_path)
        self.conf = 0.71
        # self.ip_files = ip_root
        # self.gt_files = gt_root

    def __getitem__(self, item):
        ip_img = cv2.imread(self.ip_files[item % len(self.ip_files)])
        ip_resized = cv2.resize(ip_img, self.img_size, interpolation=cv2.INTER_LINEAR)
        # ip_cvt = cv2.cvtColor(ip_resized, cv2.COLOR_BGR2RGB).astype('float32')
        ip = np.moveaxis(ip_resized, -1, 0).astype('float32')
        ip_tensor = torch.from_numpy(ip)


        gt_img = cv2.imread(self.gt_files[item % len(self.gt_files)])
        gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
        gt_resized = cv2.resize(gt_img, self.img_size, interpolation=cv2.INTER_NEAREST)
        gt1 = np.expand_dims(np.array(gt_filter(gt_resized), dtype=np.float32), axis=0)
        gt1_tensor = torch.from_numpy(gt1)

        # gt0 = 1 - gt1
        # gt = torch.from_numpy(np.concatenate((gt0, gt1), axis=0))
        dict = {"Image": ip_tensor, "GroundTruth": gt1_tensor}
        return dict

    def __len__(self):
        return len(self.ip_files)



def custom_image_data_loader(dataset, batch_size, shuffle=True):
    dataset_size = len(dataset)
    indices = np.arange(dataset_size)

    if shuffle:
        np.random.shuffle(indices)  # Shuffle the dataset indices

    for start_idx in range(0, dataset_size, batch_size):
        end_idx = min(start_idx + batch_size, dataset_size)  # Avoid going out of bounds
        batch_indices = indices[start_idx:end_idx]

        batch = []
        for idx in batch_indices:
            sample = dataset[idx]
            batch.append(sample)

        yield batch


def seperate_dataset(path_to_dataset):
    image_dir = path_to_dataset + 'camera_output/'
    image_list = os.listdir(image_dir)
    total = len(image_list)
    if (split_ratio[0] + split_ratio[1] + split_ratio[2])!= 100:
        print("The Split ratio in definitions is not correct")
        exit()
    train_num = int(split_ratio[0] * total / 100)
    valid_num = int(split_ratio[1] * total / 100)

    train_images = random.sample(image_list, train_num)
    for element in train_images:
        image_list.remove(element)

    valid_images = random.sample(image_list, valid_num)
    for element in valid_images:
        image_list.remove(element)

    test_images = image_list

    print(len(train_images))
    print(len(valid_images))
    print(len(test_images))

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)

    copy_after_split(train_images, train_dir)
    copy_after_split(valid_images, valid_dir)
    copy_after_split(test_images, test_dir)


def copy_after_split(image_list, dir_path):
    img_des = dir_path + 'camera_output/'
    top_des = dir_path + 'top_view/'

    os.makedirs(img_des, exist_ok=True)
    os.makedirs(top_des, exist_ok=True)

    for image in image_list:
        src_img = dataset_path + 'camera_output/' + image
        src_top = dataset_path + 'top_view/' + image

        des_img = img_des + image
        des_top = top_des + image
        shutil.copy(src_img, des_img)
        shutil.copy(src_top, des_top)

#for evansdale data
# def copy_after_split(image_list, dir_path):
#     img_des = dir_path + 'camera_output/'
#     top_des = dir_path + 'top_view/'
#
#     os.makedirs(img_des, exist_ok=True)
#     os.makedirs(top_des, exist_ok=True)
#
#     filter = cv2.imread("Extra_material/with_filter_Evansdale.png")
#
#     for image in image_list:
#         src_img = dataset_path + 'camera_output/' + image
#         src_top = dataset_path + 'top_view/' + image
#
#         top_img = cv2.imread(src_top)
#         top_img[filter==255] = 255
#
#         des_img = img_des + image
#         des_top = top_des + image
#         shutil.copy(src_img, des_img)
#         cv2.imwrite(des_top, top_img)
#         # shutil.copy(src_top, des_top)


if __name__=='__main__':
    seperate_dataset(dataset_path)
