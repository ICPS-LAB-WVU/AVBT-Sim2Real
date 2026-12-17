import os
import csv
import cv2
import math
import torch
import time
import numpy as np
from ultralytics import YOLO
from definitions import *
from Additional_functions import *
from proposed_model.main_model import study4model
from definitions import junction_name
# from Models.LSSmodel import LSSModel


class data_process:
    def __init__(self, yolowt_path):
        self.yolo_model = YOLO(yolowt_path)
        self.img_size = (640, 640)
        self.conf = 0.71

    def get_image_data(self, img_path, gt_path):
        ip_img = cv2.imread(img_path)
        ip_resized = cv2.resize(ip_img, self.img_size, interpolation=cv2.INTER_LINEAR)
        # ip_cvt = cv2.cvtColor(ip_resized, cv2.COLOR_BGR2RGB).astype('float32')
        ip = np.moveaxis(ip_resized, -1, 0).astype('float32')
        ip_tensor = torch.from_numpy(ip)

        detect_result = self.yolo_model.predict(ip_resized, verbose=False)
        list_boxes = detected_boxes(detect_result, self.conf)
        boxes = torch.from_numpy(np.array(list_boxes).astype('float32')).unsqueeze(1)
        img_box = self.draw_boxes(ip_resized, list_boxes)

        gt_img = cv2.imread(gt_path)
        gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
        gt_resized = cv2.resize(gt_img, self.img_size, interpolation=cv2.INTER_NEAREST)
        gt1 = np.expand_dims(np.array(gt_filter(gt_resized), dtype=np.float32), axis=0)
        gt1_tensor = torch.from_numpy(gt1)

        # gt0 = 1 - gt1
        # gt = torch.from_numpy(np.concatenate((gt0, gt1), axis=0))
        dict = {"Image": ip_tensor, "GroundTruth": gt1_tensor, "boxes": boxes, "img_boxes": img_box}

        return dict

    def draw_boxes(self, image, boxes):
        for box in boxes:
            image = cv2.rectangle(image, (box[0],box[1]), (box[2], box[3]), (255,0,0), 2)
        return image

def count_non_connected_blobs(binary_image):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=4)
    return centroids


def calculate_distance(point1, point2):
    x1, y1 = point1
    x2, y2 = point2
    return math.sqrt((x2-x1)**2 + (y2-y1)**2 )


def check_nan(value):
    if math.isinf(value):
        return True
    elif math.isnan(value):
        return True
    else:
        return False



if __name__=="__main__":
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = study4model()
    model.to(device)
    model_path = "Outputs/Model_wt/proposed_model.pth"
    model.load_state_dict(torch.load(model_path, map_location='cuda:0'))

    os.makedirs("Outputs/result_output", exist_ok=True)

    model.eval()

    process = data_process(yolowt_path)

    test_dir = "Dataset/" + "Mcdonald_junc/" + "test/camera_output/"
    csv_path = "Outputs/result_output/result.csv"
    csv_extra_path = "Outputs/result_output/result_extra.csv"
    op_mask_dir = "Outputs/result_output/op_img/"
    op_box_dir = "Outputs/result_output/img_with_box/"
    os.makedirs(op_mask_dir, exist_ok=True)
    os.makedirs(op_box_dir, exist_ok=True)
    test_images = os.listdir(test_dir)

    sum_dsc = 0
    sum_f1 = 0
    sum_iou = 0
    count = 0

    dsc_list, f1_list, iou_list, biou_list, hd_list, sen_list, specificity_list = [], [], [], [], [], [], []

    predicted_count = []
    gt_count = []

    with open(csv_path, mode='w', newline='') as file, open(csv_extra_path, mode='w', newline='') as file_extra:
        writer = csv.writer(file)
        writer.writerow(["Image", "op_centroid", "gt_centroid", "Distance", "DSC"])

        write_extra = csv.writer(file_extra)
        write_extra.writerow(["Image", "precision", "recall", "sensitivity"])
        for image in test_images:
            image_path = test_dir + image
            gt_path = image_path.replace('camera_output', 'top_view')

            processed_data = process.get_image_data(image_path, gt_path)
            cv2.imwrite(op_box_dir + image, processed_data["img_boxes"])

            output = model(processed_data["Image"].float().unsqueeze(dim=0).to(device), [processed_data['boxes'].float().to(device)])

            result_image = output.detach().cpu().numpy()
            r_image = result_image[0, 0, :, :]
            # r_image[r_image > 0.9] = 1.0
            # cv2.imwrite(op_mask_dir+image, r_image)

            output_centroids = count_non_connected_blobs(result_image[0, 0, :, :].astype("uint8"))[1:]

            gt_centroids = count_non_connected_blobs(processed_data["GroundTruth"][0].numpy().astype("uint8"))[1:]
            # print(processed_data["GroundTruth"].size())
            # print(output.size())
            dsc = dice_similarity_coefficient(processed_data["GroundTruth"].float().unsqueeze(dim=0).to(device), output)
            sum_dsc = sum_dsc + dsc.item()
            dsc_list.append(dsc.item())
            if dsc.item()<0.9:
                predicted_count.append(len(processed_data["boxes"]))
                gt_count.append(len(output_centroids))
            else:
                predicted_count.append(len(output_centroids))
                gt_count.append(len(output_centroids))

            gt_mask = processed_data["GroundTruth"][0].detach().cpu().numpy().astype("uint8")
            predicted_mask = r_image
            predicted_mask[predicted_mask<0.5]=0
            predicted_mask[predicted_mask>0.5] = 1
            cv2.imwrite(op_mask_dir + image, predicted_mask)
            # print(image)

            iou_score = calculate_iou(gt_mask, predicted_mask)
            f1_score = calculate_f1_score(gt_mask, predicted_mask.astype("uint8"))
            r_score = calculate_recall(gt_mask, predicted_mask)
            p_score = calculate_precision(gt_mask, predicted_mask)
            sen_score = calculate_sensitivity(gt_mask, predicted_mask)
            specificity_score = calculate_specificity(gt_mask, predicted_mask)
            biou_score = boundary_iou(gt_mask.astype(np.uint8), predicted_mask.astype(np.uint8), boundary_thickness=5)
            hd_dist = hausdorff_distance(gt_mask, predicted_mask)

            f1_list.append(f1_score)
            iou_list.append(iou_score)
            # pre_list.append(p_score)
            # recall_list.append(r_score)
            sen_list.append(sen_score)
            specificity_list.append(specificity_score)
            biou_list.append(biou_score)

            nan_value = check_nan(hd_dist)
            if not nan_value:
                hd_list.append(hd_dist)

            count = count + 1

            if len(output_centroids) < 1:
                writer.writerow(
                    [image, 0, 0, 0, dsc.item(), biou_score, iou_score, f1_score])
            for op_centroid in output_centroids:
                distance = 1000.0
                cp_centroid = None
                for gt_centroid in gt_centroids:
                    dist = calculate_distance(op_centroid, gt_centroid)
                    if dist < distance:
                        distance = dist
                        cp_centroid = gt_centroid
                writer.writerow([image, op_centroid, cp_centroid, distance, 0 ])
            write_extra.writerow([image, p_score, r_score, sen_score])

        # print(predicted_count)
        # print(gt_count)

        false_positive = 0
        false_negative = 0

        for p, g in zip(predicted_count, gt_count):
            if p - g > 0:
                false_positive += (p - g)
            elif p - g < 0:
                false_negative += (g - p)

        print("Total False Positives:", false_positive)
        print("Total False Negatives:", false_negative)
        print(sum(gt_count))
        print(sum(predicted_count))
        print("************")
    print(count)
    print(sum_dsc)
    print(sum_dsc/count)
    print("dsc mean: ", np.mean(dsc_list))
    print("std dsc: ", np.std(dsc_list))

    print("iou mean: ", np.mean(iou_list))
    print("std iou: ", np.std(iou_list))

    print("f1 mean: ", np.mean(f1_list))
    print("std f1: ", np.std(f1_list))

    print("sensitivity mean: ", np.mean(sen_list))
    print("sensitivity std: ", np.std(sen_list))

    print("specificity mean: ", np.mean(specificity_list))
    print("specificity std: ", np.std(specificity_list))

    # print("recall mean: ", np.mean(recall_list))
    # print("std recall: ", np.std(recall_list))
    #
    # print("precision mean: ", np.mean(pre_list))
    # print("precision std: ", np.std(pre_list))

    # print(hd_list)
    print("boundary_iou mean: ", np.mean(biou_list))
    print("boundary_iou std: ", np.std(biou_list))

    print("hausdorff mean: ", np.mean(hd_list))
    print("hausdorff std: ", np.std(hd_list))
