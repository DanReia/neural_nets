from pathlib import Path
import torch
from torch.utils.data import Dataset
import requests
import numpy as np

torch.manual_seed(0)

HERE = Path(__file__).parent  # vanilla_gan
BATCH_SIZE = 128


class DSpritesDataset(Dataset):
    def __init__(self, root, download: bool):
        self.root = Path(root).absolute()
        if not download:
            exists = self.root.joinpath("dsprites.npz")
            if not exists:
                raise FileNotFoundError(f"File not found at {self.root}")
        else:
            self.download_data()

        # Load the data
        data = np.load(
            self.root.joinpath("dsprites.npz"), allow_pickle=True, encoding="latin1"
        )
        self.imgs = data["imgs"]  # shape: (737280, 64, 64)
        self.latents_values = data["latents_values"]  # continuous factors
        self.latents_classes = data["latents_classes"]  # discrete factor indices

    def download_data(self):
        url = "https://github.com/deepmind/dsprites-dataset/raw/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
        print("Downloading dSprites dataset...")
        r = requests.get(url, stream=True)
        with open(self.root.joinpath("dsprites.npz"), "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.imgs[idx]).unsqueeze(0).float()  # (1, 64, 64)
        y = torch.from_numpy(self.latents_classes[idx]).long()  # (6,)
        return x, y


if __name__ == "__main__":
    dataset = DSpritesDataset(root=HERE, download=False)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    print(dataloader)
