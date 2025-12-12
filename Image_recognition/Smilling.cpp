#include "opencv2/objdetect.hpp" // Face and smile regonition
#include "opencv2/highgui.hpp"
#include "opencv2/imgproc.hpp" // Image processing
#include "opencv2/videoio.hpp" // Video capture and webcam access
#include <iostream>
#include <chrono> // To measure time intervals


using namespace std;
using namespace cv; // Allows to create a matrix to store frames (MAT)
int framecounter = 0; //Adding a frame counter to count the number of frames processed
bool smiletimer = false; //creating a bolean smiletimer to check if the smile timer is running
chrono::high_resolution_clock::time_point smileTimeStart; // Variable to store the start time of the smile



void detectAndDraw(Mat& img, CascadeClassifier& cascade,
    CascadeClassifier& nestedCascade,
    double scale, bool tryflip); // Img, Face detector, smile detector, resize the image, and try to flip it


int main(int argc, const char** argv) // n� of arguments and a variable to hold strings
{
    string cascadeName;
    string nestedCascadeName; // variables for face detction and smile recognitions

    VideoCapture capture; // open CV class used to open the camera
    Mat frame, image; // Frame will store each frame - image is declared but not used yet
    string inputName; // Only relevant if instead we wanted to upload a video
    bool tryflip; // True- detects flipped image False - detects regular image
    CascadeClassifier cascade, nestedCascade; // Objects of CascadeClassifier class
    double scale; // Scale factor to resize the image



    cv::CommandLineParser parser(argc, argv,
        "{help h||}{scale|2|}" // Potention alteration (make the sdefault value be two, the camera runs more fluetly)
        "{cascade|data/haarcascades/haarcascade_frontalface_alt.xml|}"
        "{smile-cascade|data/haarcascades/haarcascade_smile.xml|}"
        "{try-flip||}{@input||}"
        "{camera|0|Camera device number.}"); // CommandLineParser is an Open CV helper class
    // It reads command line options easily. argc and argv have to be typed to know which arguments the uer typed
    // Its like " Here is what the user can type and these are the defaults.
    // general sytanx {opitionName|defaultValue\helpText}


    cascadeName = samples::findFile(parser.get<string>("cascade"));
    // It basically says what face detector shoudl I use? and then stores it in  cascadeName

    nestedCascadeName = samples::findFile(parser.get<string>("smile-cascade"));



    if (!cascade.load(cascadeName))
    {
        cout << "--(!)Error loading face cascade\n";
        return -1; //Stop the program immeadiatly
    }; // If the program fails to download the face detector file into the object cascade then an error message appears



    if (!nestedCascade.load(nestedCascadeName))
    {
        cout << "--(!)Error loading eyes_r cascade\n";
        return -1;
    }; // Same as above but with the smile detector




    tryflip = parser.has("try-flip"); // checks if the user tried to flip the image
    inputName = parser.get<string>("@input");
    scale = parser.get<int>("scale"); // gets the user-specifized scale factor

    int camera_device = parser.get<int>("camera");


    capture.open(camera_device);

    if (capture.isOpened())
    {
        for (;;) // Same as uisng while true
            // It will run until the user defines it wants to close it
        {
            capture >> frame; // Think of capture as a tap of water. Frame is a cup.
            // every time you call capture >> frame, you fill the cup with the next frame




            if (frame.empty())  // Safety check in case the camera isn't working
                break; // Breaks if the camera isn't working




            Mat frame1 = frame.clone(); // Makes a copy of the frame so the original is still unchanged
            detectAndDraw(frame1, cascade, nestedCascade, scale, tryflip);
            // frame1 - the copied frame to draw on
            // cascade - Face detector
            // nestedCascade - Smile detector
            // Scale - factor for resizing
            // tryflip - Whether to detect faces in mirrored images

			framecounter++; // Increment the frame counter by one every loop




                char c = (char)waitKey(10); // Waits 10 miliseconds for the user to press any key
            if (c == 27 || c == 'q' || c == 'Q')
                break; // If the key q or Q is pressed the program Quits
        }

    }

    return 0;
}

void detectAndDraw(Mat& img, CascadeClassifier& cascade,
    CascadeClassifier& nestedCascade,
    double scale, bool tryflip)
{
    vector<Rect> faces, faces2;
    // faces refers to the list of faces found in the original frame
    // Faces2 to referes to the faces found in the flipped frame if tryflip == true
    // Rect referes to a rectangle with x and y representing the width and height of the face 

    const static Scalar colors[] =
    {
        Scalar(255,0,0),    // blue
        Scalar(255,128,0),  // light blue
        Scalar(255,255,0),  // cyan
        Scalar(0,255,0),    // green
        Scalar(0,128,255),  // orange
        Scalar(0,255,255),  // yellow
        Scalar(0,0,255),    // red
        Scalar(255,0,255)   // purple
    };
    Mat gray, smallImg;
    cvtColor(img, gray, COLOR_BGR2GRAY); // Converts the original image to gray
    // Gray images are processed faster


    double fx = 1 / scale;


    resize(gray, smallImg, Size(), fx, fx, INTER_LINEAR_EXACT);
    // resize is going to creat SmallImg, a smaller grayscale version
    // fx is the factor, if scale = 2 then fx equal 0.5

    equalizeHist(smallImg, smallImg);
    // This is a fucntion that improves contrast
    // function(input image, output image)


    cascade.detectMultiScale(smallImg, faces, 1.1, 2, 0 | CASCADE_SCALE_IMAGE, Size(20, 20)); // altera��o de 30 para 20 
    // detectMultiScale is a method of the cascadeClassifier class
    // its job is to detect objects in an image
    // faces outputs a vector of rectangles with the found faces
    // 1.1 More on this below
    // 2 is the minimum number of rectangles needed nearby to consider a detection valid



    if (tryflip)
    {
        flip(smallImg, smallImg, 1);
        // It flips the SmallImg horizontally

        cascade.detectMultiScale(smallImg, faces2, 1.1, 2, 0 | CASCADE_SCALE_IMAGE, Size(30, 30));


        for (vector<Rect>::const_iterator r = faces2.begin(); r != faces2.end(); ++r)
        {
            faces.push_back(Rect(smallImg.cols - r->x - r->width, r->y, r->width, r->height));
        } // Moves the rectangle to the flipped image
    }

    for (size_t i = 0; i < faces.size(); i++)

    {
        Rect r = faces[i]; // Loop goes through each face one by one

        // Draw Face Detection Rectangle


        // 1. Create a new rectangle scaled back to the original 'img' size using the 'scale' factor


        // We do the detection on a small gray image, but drawing the rectangle would look too small.
        // Instead we multiply the rectangle size by the scale factor which makes it normal sized
        // Cv round simply makes the numbers round, since pixels can only take those values
        Rect original_r = Rect(cvRound(r.x * scale), cvRound(r.y * scale), cvRound(r.width * scale), cvRound(r.height * scale));

        // 2. Select a color based on the face index (to cycle through colors[])
        Scalar color = colors[3]; // We'll go with 3 just to have variety

        // 3. Draw the rectangle on the original image (img)
        rectangle(img, original_r, color, 3, 8, 0); // Thickness of 3 pixels


        Mat smallImgROI; // Creating a matrix to hold the region of interest
        vector<Rect> nestedObjects; // Creates an empty list to store rectangles detected in the nested cascade
        // In this case, smiles



        const int half_height = cvRound((float)r.height / 2);
        r.y = r.y + half_height;
        r.height = half_height - 1;

        // Basically cropping the picture in half to focus on the mouth

        smallImgROI = smallImg(r);
        // Storing that bottom half in a variable. The region of interest


        nestedCascade.detectMultiScale(smallImgROI, nestedObjects, 1.1, 0, 0 | CASCADE_SCALE_IMAGE, Size(30, 30));
        // Simle detector object using only the region of interest


        const int smile_neighbors = (int)nestedObjects.size();
        // nestedObjects list of rectangles detected by the smile detector inside the region of interest
        // nestedObjects.size() how many rectangles were found
        // smile_neighbors stores this number


        static int max_neighbors = -1;
        // Static - the variable remembers its value between function calls
        // max_neighbors - highest number of smile detections seen so far


        static int min_neighbors = -1;
        // min_neighbors - lowest number of smile detections seen so far


        if (min_neighbors == -1) min_neighbors = smile_neighbors;
        max_neighbors = MAX(max_neighbors, smile_neighbors);
        // We set the minimum value of smile rectangles seen and the maximum



        float intensityZeroOne = ((float)smile_neighbors - min_neighbors) / (max_neighbors - min_neighbors + 1);
        if (intensityZeroOne > 0.50 && intensityZeroOne < 0.67) { // If the number of rectangles in the frame is  atleast two then there is a smile

            putText(img, "Faint smile!!!", Point2f(100, 100), FONT_HERSHEY_PLAIN, 2, Scalar(0, 0, 255));
            // putText writes on the image
            // point2f gives the position of the text
            // scalar gives the color of the text
            string folderPath = string("../Images/") + "frame_" + to_string(framecounter) + ".png"; //Where the image prints are going to be stored.
			imwrite(folderPath, img);// imwrite saves an image to the path 
            

		}
		else if (intensityZeroOne > 0.67 && intensityZeroOne < 0.80) { 
            putText(img, "Medium smile!!!", Point2f(100, 100), FONT_HERSHEY_PLAIN, 2, Scalar(0, 0, 255, 255));
            string folderPath = string("../Images/") + "frame_" + to_string(framecounter) + ".png";
            imwrite(folderPath, img);


            if (!smiletimer) {
                smileTimeStart = chrono::high_resolution_clock::now();
                smiletimer = true;
            }
        }else if (intensityZeroOne > 0.80) { 
            putText(img, "Big smile!!!", Point2f(100, 100), FONT_HERSHEY_PLAIN, 2, Scalar(0, 0, 255, 255));
            string folderPath = string("../Images/") + "frame_" + to_string(framecounter) + ".png";
            imwrite(folderPath, img);

            if (!smiletimer) {
                smileTimeStart = chrono::high_resolution_clock::now();
                smiletimer = true;
            }
        }else {
			putText(img, "Try getting closer!", Point2f(100, 100), FONT_HERSHEY_PLAIN, 2, Scalar(0, 128, 255)); //In case no smile is detected write this on the screen

                if (smiletimer) {

					chrono::duration<double> smileDuration = chrono::high_resolution_clock::now() - smileTimeStart; // Calculate the duration of the smile
                    

					cout << "You were smilling for " << smileDuration.count() << " seconds!" << endl; // Output the duration to the console

					smiletimer = false; // Reset the smile timer
                }
        }
       

    }

    imshow("result", img);

}