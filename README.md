# CNN as a Service
This codebase contains the files that are needed for hosting a CNN model in a server using Pytorch, Docker, and FastAPI. 
This is to serve as an illustrative tool see how to host a model and interact with the web application.

## Steps to Run
1. Create docker image
2. Start docker image
3. Go to ```localhost:8000```
4. Upload the ```output_image.png```
5. Click Predict

### Docker Instructions
When using the command line, navigate into the git repository and run
* To create the docker image, run ```docker build -t image-classifier .```
* To create and start the docker container, run ```docker run -p 8000:8000 --name cnn image-classifier```
* To remove the docker container, run ```docker rm cnn```
* To remove the docker image, run ```docker rmi image-classifier```
