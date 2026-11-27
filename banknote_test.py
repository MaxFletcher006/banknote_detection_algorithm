from banknote_detection import detection 

if __name__ == "__main__":
    mnt_result = detection(
        input_img="mnt_test.jpg",
        temp_img="./mnt_reference",
        output_img="./output/mnt_det.jpg",
        currency="₮"
	)

    # usd_result = detection(
    #     input_img="usd_test.jpg",
    #     temp_img="./usd_reference",
    #     output_img="./output/usd_det.jpg",
    #     currency="$"
    # )
