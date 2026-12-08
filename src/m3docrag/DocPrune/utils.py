from pathlib import Path
import pickle
import os


def resultManager(file_name, folder_path, new_result):
    """Append `new_result` to the list of results pickled in folder_path/file_name."""
    Path(folder_path).mkdir(parents=True, exist_ok=True)
    file_path = os.path.join(folder_path, file_name)
    try:
        with open(file_path, 'rb') as picklefile:
            results = pickle.load(picklefile)
    except FileNotFoundError:
        results = []

    results.append(new_result)
    with open(file_path, 'wb') as picklefile:
        pickle.dump(results, picklefile)
    print(f"saved result path : {file_path}")
