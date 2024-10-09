This document provides a summary of the organization of the CIFAR-100 dataset for training and testing purposes.
downloaded link: https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz

## Dataset Overview
The CIFAR-100 dataset consists of 100 classes, each containing 600 images. The dataset is split into a training set of 50,000 images and a test set of 10,000 images. Each image is a 32x32 color image.

## Folder Structure
- **Train Directory**: `{train_dir}`
- **Test Directory**: `{test_dir}`

## CSV Files
The following CSV files have been generated to store image filenames along with their corresponding labels:

- **Training Labels**: `{train_csv_path}`
  - Contains three columns:
    - `filename`: Name of the image file.
    - `label`: Numeric representation of the fine class label (0-99).
    - `category`: Numeric representation of the coarse class label (0-19).

- **Testing Labels**: `{test_csv_path}`
  - Contains the same columns as the training labels CSV file.

## Label Description
- **Coarse Labels (category)**: 20 distinct categories (0-19).
- **Fine Labels (label)**: 100 distinct classes (0-99).


## Coarse Labels
| Coarse Label Number | Coarse Label Name              |
|---------------------|--------------------------------|
| 0                   | aquatic mammals                |
| 1                   | fish                           |
| 2                   | flowers                        |
| 3                   | food containers                |
| 4                   | fruit and vegetables           |
| 5                   | household electrical devices   |
| 6                   | household furniture            |
| 7                   | insects                        |
| 8                   | large carnivores               |
| 9                   | large man-made outdoor things  |
| 10                  | large natural outdoor scenes   |
| 11                  | large omnivores and herbivores |
| 12                  | medium mammals                 |
| 13                  | non-insect invertebrates       |
| 14                  | people                         |
| 15                  | reptiles                       |
| 16                  | small mammals                  |
| 17                  | trees                          |
| 18                  | vehicles 1                     |
| 19                  | vehicles 2                     |



## Fine Labels

| Fine Label Number | Fine Label Name      |
|-------------------|----------------------|
| 0                 | apple                |
| 1                 | aquarium fish        |
| 2                 | baby                 |
| 3                 | bear                 |
| 4                 | beaver               |
| 5                 | bed                  |
| 6                 | bee                  |
| 7                 | beetle               |
| 8                 | bicycle              |
| 9                 | bottle               |
| 10                | bowl                 |
| 11                | boy                  |
| 12                | bridge               |
| 13                | bus                  |
| 14                | butterfly            |
| 15                | camel                |
| 16                | can                  |
| 17                | castle               |
| 18                | caterpillar          |
| 19                | cattle               |
| 20                | chair                |
| 21                | chimpanzee           |
| 22                | clock                |
| 23                | cloud                |
| 24                | cockroach            |
| 25                | couch                |
| 26                | cra                  |
| 27                | crocodile            |
| 28                | cup                  |
| 29                | dinosaur             |
| 30                | dolphin              |
| 31                | elephant             |
| 32                | flatfish             |
| 33                | forest               |
| 34                | fox                  |
| 35                | girl                 |
| 36                | hamster              |
| 37                | house                |
| 38                | kangaroo             |
| 39                | keyboard             |
| 40                | lamp                 |
| 41                | lawn mower           |
| 42                | leopard              |
| 43                | lion                 |
| 44                | lizard               |
| 45                | lobster              |
| 46                | man                  |
| 47                | maple tree           |
| 48                | motorcycle           |
| 49                | mountain             |
| 50                | mouse                |
| 51                | mushroom             |
| 52                | oak tree             |
| 53                | orange               |
| 54                | orchid               |
| 55                | otter                |
| 56                | palm tree            |
| 57                | pear                 |
| 58                | pickup truck         |
| 59                | pine tree            |
| 60                | plain                |
| 61                | plate                |
| 62                | poppy                |
| 63                | porcupine            |
| 64                | possum               |
| 65                | rabbit               |
| 66                | raccoon              |
| 67                | ray                  |
| 68                | road                 |
| 69                | rocket               |
| 70                | rose                 |
| 71                | sea                  |
| 72                | seal                 |
| 73                | shark                |
| 74                | shrew                |
| 75                | skunk                |
| 76                | skyscraper           |
| 77                | snail                |
| 78                | snake                |
| 79                | spider               |
| 80                | squirrel             |
| 81                | streetcar            |
| 82                | sunflower            |
| 83                | sweet pepper         |
| 84                | table                |
| 85                | tank                 |
| 86                | telephone            |
| 87                | television           |
| 88                | tiger                |
| 89                | tractor              |
| 90                | train                |
| 91                | trout                |
| 92                | tulip                |
| 93                | turtle               |
| 94                | wardrobe             |
| 95                | whale                |
| 96                | willow tree          |
| 97                | wolf                 |
| 98                | woman                |
| 99                | worm                 |
