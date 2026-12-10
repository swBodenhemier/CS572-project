import glob

import ijson
import kagglehub
import pandas as pd


def main():
    print("[*] - Fetching spotify tracks")
    spotify_tracks_path = kagglehub.dataset_download(
        "maharshipandya/-spotify-tracks-dataset"
    )
    print("[*] - Done fetching tracks\n")

    track_df = pd.read_csv(f"{spotify_tracks_path}/dataset.csv")
    track_df = track_df.rename(columns={"track_id": "track_uri"})
    track_df = track_df.drop(columns="Unnamed: 0")
    track_df.to_csv("data/tracks.csv", index=False)

    print("[*] - Fetching spotify playlists")
    spotify_playlists_path = kagglehub.dataset_download("himanshuwagh/spotify-million")
    print("[*] - Done fetching playlists\n")

    available_uris = set(
        track_df["track_uri"].dropna().apply(lambda x: f"spotify:track:{x}")
    )
    paths = glob.glob(spotify_playlists_path + "/data/mpd.slice.*.json", recursive=True)

    print(f"[*] - {len(paths)} data paths fetched\n")

    playlists_df = pd.DataFrame()

    print("[*] - Extracting playlists with >= 50 matched tracks")
    for path in paths:
        playlists = []
        with open(path, "rb") as f:
            for playlist in ijson.items(f, "playlists.item"):
                playlists.append(playlist)

        temp_df = pd.DataFrame(playlists)
        temp_df["tracks"] = temp_df["tracks"].apply(
            lambda tracks: [
                track for track in tracks if track.get("track_uri") in available_uris
            ]
        )
        temp_df["total_tracks"] = temp_df["num_tracks"]
        temp_df["num_tracks"] = temp_df["tracks"].apply(lambda x: len(x))
        temp_df = temp_df[temp_df["num_tracks"] > 50]
        playlists_df = pd.concat([playlists_df, temp_df])
    print("[*] - Done extracting playlists, saving...")

    # Preserve playlist membership: essential for self-supervised training and evaluation.
    playlists_df.to_csv("data/playlists.csv", index=False)
    playlist_tracks_df = pd.json_normalize(
        [
            (dict(track, pid=playlist["pid"]))
            for _, playlist in playlists_df.iterrows()
            for track in playlist["tracks"]
        ]
    )
    playlist_tracks_df.to_csv("data/playlist_tracks.csv", index=False)
    print("[*] - Done!")


if __name__ == "__main__":
    main()
