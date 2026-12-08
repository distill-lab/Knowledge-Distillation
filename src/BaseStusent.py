import torch    
import torch.nn as nn

class SmallCNN(nn.Module):

    def __init__(self, num_classes=8, channels=(2, 4, 8, 16)):
        super().__init__()
        c1, c2, c3, c4 = channels

        self.conv1= nn.Conv2d(in_channels=3, out_channels=c1, kernel_size=3,padding=1, stride=1, bias=False)
        self.bn1= nn.BatchNorm2d(num_features=c1)
        self.relu1= nn.ReLU()
        self.Pool1=nn.MaxPool2d(kernel_size=2,stride=2)

        self.conv2= nn.Conv2d(in_channels=c1, out_channels=c2, kernel_size=3,padding=1, stride=1, bias=False)
        self.bn2= nn.BatchNorm2d(num_features=c2)
        self.relu2= nn.ReLU()
        self.Pool2=nn.MaxPool2d(kernel_size=2,stride=2)

        self.conv3= nn.Conv2d(in_channels=c2, out_channels=c3, kernel_size=3,padding=1, stride=1, bias=False)
        self.bn3= nn.BatchNorm2d(num_features=c3)
        self.relu3= nn.ReLU()
        self.Pool3=nn.MaxPool2d(kernel_size=2,stride=2)

        
        self.conv4= nn.Conv2d(in_channels=c3, out_channels=c4, kernel_size=3,padding=1, stride=1, bias=False)
        self.bn4= nn.BatchNorm2d(num_features=c4)
        self.relu4= nn.ReLU()
        self.Pool4=nn.MaxPool2d(kernel_size=2,stride=2)

        self.avgpool=nn.AdaptiveAvgPool2d(output_size=(1,1))
        self.flatten= nn.Flatten(start_dim=1)
        self.fc= nn.Linear(in_features=c4, out_features=num_classes)

        

    def forward(self, x):
        x = self.conv1(x)
        x= self.bn1(x)
        x= self.relu1(x)
        x= self.Pool1(x)

        x = self.conv2(x)
        x= self.bn2(x)
        x= self.relu2(x)
        x= self.Pool2(x)

        x = self.conv3(x)
        x= self.bn3(x)
        x= self.relu3(x)
        x= self.Pool3(x)
        
        x = self.conv4(x)
        x= self.bn4(x)
        x= self.relu4(x)
        x= self.Pool4(x)

        x=self.avgpool(x)
        x= self.flatten(x)
        x= self.fc(x)

        return x


if __name__ == "__main__":
    model= SmallCNN()
    model.eval()
    x= torch.randn(2, 3, 224, 224)
    output = model(x)
    print(output)



