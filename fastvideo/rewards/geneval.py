# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]

import io
import pickle

import requests


class GenEvalRewardModel(object):
    def __init__(self, url, batch_size=24, retries=10):
        self.url = url
        self.batch_size = batch_size
        self.retries = retries

    def __call__(self, images, metadata):
        all_rewards = []
        all_successes = []
        for i in range(0, len(images), self.batch_size):
            for _ in range(self.retries):
                try:
                    jpeg_data = []
                    for image in images[i : i + self.batch_size]:
                        buffered = io.BytesIO()
                        image.save(buffered, format="JPEG")
                        jpeg_data.append(buffered.getvalue())
                    data = {
                        "images": jpeg_data,
                        "meta_datas": metadata[i : i + self.batch_size],
                        "only_strict": True,
                    }

                    data_bytes = pickle.dumps(data)
                    response = requests.post(self.url, data=data_bytes, timeout=600)

                    response_data = pickle.loads(response.content)
                    rewards = response_data["scores"]
                    successes = [1] * len(response_data["scores"])
                    break
                except Exception as e:
                    rewards = [0.0] * len(images[i : i + self.batch_size])
                    successes = [0] * len(images[i : i + self.batch_size])
                    print(f"Error computing reward with GenEvalRewardModel: {e}")

            all_rewards.extend(rewards)
            all_successes.extend(successes)

        print(f"Rewards: {all_rewards}")
        print(f"Successes: {all_successes}")
        return all_rewards, all_successes
