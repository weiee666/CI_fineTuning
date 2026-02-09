#!/usr/bin/env python
import os
import json
import shutil
import csv

#script to segment videos to ensure no video of the AnnChor dataset is longer than 1280 frames/ 53 seconds.
#To align more to the Charades dataset used with CF networks which has an average video length of 30s

videos_src_folder = "/Users/admin/Desktop/CI_fineTuning/UJAnnChor/AnnChor1000-Original-Videos" # Update here
save_folder = "/Users/admin/Desktop/CI_fineTuning/UJAnnChor/ToSegmentLast_Done/" # Update here

ffmpeg_flags = "-y"

# Mapping from the numeric BalletSteps to descriptive names
BALLET_STEP_MAP = {
    "0": "ExtDerriereOnRight",
    "1": "ExtDerriereOnLeft",
    "2": "Courus",
    "3": "EchappeSecond",
    "4": "CabrioleDevantRight",
    "5": "CabrioleDevantLeft",
    "6": "GrandJeteRight",
    "7": "GrandJeteLeft",
    "8": "PirouetteRight",
    "9": "PirouetteLeft",
    "10": "SissonneFRight",
    "11": "SissonneFLeft",
    "12": "ExtSecondRight",
    "13": "ExtSecondLeft",
    "14": "TourEnLair",
    "15": "CabrioleDerriereRight",
    "16": "CabrioleDerriereLeft",
    "17": "BalanceDCRight",
    "18": "BalanceDCLeft",
    "19": "Backwards",
}

def segment_videos(VAR):
    save_path = save_folder + VAR + "/"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        print("Save Directory created")
    else:
        print("Save directory already exists")

    videos_src_path = videos_src_folder + VAR + "/"

    # Load the Json object for the variation that contains for each video:
    try:
        with open(videos_src_path + VAR + ".json") as openfile:
            json_data = json.load(openfile)
    except Exception as e:
        print(e)
        return

    print("original json: ", json_data)

    # Prepare CSV output (one CSV per VAR)
    csv_path = os.path.join(save_path, VAR + "_ACM_extracted.csv")
    csv_header_comments = [
        '# Exported using VGG Image Annotator (http://www.robots.ox.ac.uk/~vgg/software/via)',
        '# CSV_HEADER = metadata_id,file_list,temporal_segment_start,temporal_segment_end,metadata'
    ]

    rows = []  # accumulate rows as tuples: (metadata_id, file_list, start, end, metadata_json_string)
    counter = 1

    # loop through each video entry and only extract annotated action segments
    for vid in json_data:
        vid_info = json_data[vid]
        vid_duration = round(vid_info.get("duration", 0), 3)
        actions = vid_info.get("actions", [])
        only_one_dancer = vid_info.get("onlyonedancer", vid_info.get("OnlyOneDancer?", "0"))
        # normalize only_one_dancer to string '0' or '1'
        only_one_dancer = str(int(only_one_dancer)) if str(only_one_dancer).isdigit() else str(only_one_dancer)

        input_video_path = os.path.join(videos_src_path, vid + ".mp4")
        if not os.path.exists(input_video_path):
            print(f"Warning: input video not found: {input_video_path}, skipping {vid}")
            continue

        # For each annotated action, if start and end are valid, extract that clip
        for idx, ann in enumerate(actions):
            try:
                cl = ann[0]
                st = float(ann[1])
                et = float(ann[2])
            except Exception:
                # skip if annotation is missing or malformed
                print(f"Skipping malformed annotation for {vid} annotation #{idx}: {ann}")
                continue

            if et <= st:
                print(f"Skipping annotation with non-positive duration for {vid} annotation #{idx}: start={st}, end={et}")
                continue

            # compute duration and prepare output filename
            duration = round(et - st, 3)
            segment_name = f"{vid}_{idx+1}.mp4"
            output_segment_path = os.path.join(save_path, segment_name)

            # ffmpeg: seek to start (-ss before -i for faster but slightly less accurate; use -accurate_seek and -t duration)
            command = (
                f"ffmpeg -ss {st} -accurate_seek -i \"{input_video_path}\" -t {duration} -c:v libx264 -c:a aac \"{output_segment_path}\" {ffmpeg_flags}"
            )
            print("Running:", command)
            os.system(command)

            # Build CSV row in ACM format
            metadata_id = f"{counter}_{vid}_{idx+1}"
            abs_path = os.path.abspath(output_segment_path)
            file_list_field = f"[\"file:///{abs_path}\"]"
            start_field = round(st, 3)
            end_field = round(et, 3)

            # Map BalletSteps numeric to descriptive name; if cl is numeric or string number, map it
            cl_str = str(cl)
            ballet_name = BALLET_STEP_MAP.get(cl_str, cl_str)  # fallback to original if not found

            # metadata: include BalletSteps (name) and OnlyOneDancer? from original video (as '0' or '1')
            metadata_dict = {"BalletSteps": ballet_name, "OnlyOneDancer?": str(only_one_dancer)}
            metadata_field = json.dumps(metadata_dict, ensure_ascii=False)

            rows.append((metadata_id, file_list_field, start_field, end_field, metadata_field))
            counter += 1

    # write CSV file with header comments then rows
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        for comment in csv_header_comments:
            csvfile.write(comment + "\n")
        writer = csv.writer(csvfile, quoting=csv.QUOTE_MINIMAL)
        # write rows
        for r in rows:
            writer.writerow(r)

    print(f"Finished extracting annotated segments for {VAR}. CSV written to: {csv_path}")


if __name__ == "__main__":
      for folder in os.listdir(videos_src_folder):
        segment_videos(folder)


#Overall logic:
# Get the sets' video durations from json file.

# If length <= 53 seconds:
# 	do nothing

# If length > 53 seconds and <= 106 seconds (53*2):
# 	Split the video into two parts _1 and _2 e.g. AUR0000_1.mp4 and AUR0000_2.mp4
# 	Put the correct annotations with the correct video

# If length > 106 but <= 159 (53*3)
# 	Split the video into three parts _1, _2 and _3

# Write a script to cut them so that they are max 53.3 ~ 53 seconds long (1280/24fps).

# Also be sure to cut around annotated parts.
