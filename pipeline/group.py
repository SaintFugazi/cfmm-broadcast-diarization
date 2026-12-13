import uuid
import pandas as pd
from datetime import timedelta

from utils.logger import get_logger
from utils.csv_loader import NEWS_SCHEDULE_PATH
from config.constants import GROUP_MAX_MINUTES

logger = get_logger(__name__)

class GroupTranscript:
    """Group transcripts based on datetime and program"""

    def __init__(self, db_manager, df: pd.DataFrame):
        self.db = db_manager
        self.df = df
        self.schedule = self._load_news_schedule(NEWS_SCHEDULE_PATH)

    def group(self) -> pd.DataFrame:
        df = self.df.copy()

        df = df.sort_values(
            by=['Channel Name', 'Broadcast Date', 'Broadcast Time']
        ).reset_index(drop=True)

        grouped_rows = []

        for (channel, date), group_df in df.groupby(
            ['Channel Name', 'Broadcast Date'], sort=False
        ):
            group_df = group_df.reset_index(drop=True)
            consolidated = self._consolidate_consecutive(group_df)
            day_name = pd.Timestamp(date).day_name()

            for row in consolidated:
                window = self._find_window(day_name, channel, row['Broadcast Time'])
                row['group_id'] = self._generate_group_id(
                    str(date), channel, str(row['Broadcast Time']), row['Plain Text']
                )
                row['program_id'] = self._generate_program_id(str(date), channel, window)
                row['Channel Name'] = channel
                row['Broadcast Date'] = date
                grouped_rows.append(row)

        result_df = pd.DataFrame(grouped_rows)

        transcript_data = []
        for _, row in result_df.iterrows():
            transcript_data.append({
                'group_id': row['group_id'],
                'broadcast_date': row['Broadcast Date'].strftime('%Y-%m-%d'),
                'broadcast_time': str(row['Broadcast Time']),
                'broadcast_end_time': str(row['Broadcast End Time']),
                'program_title': row['Program Title'],
                'channel_name': row['Channel Name'],
                'plain_text': row['Plain Text'],
                'program_id': row['program_id'],
            })

        logger.info(f"Grouped into {len(result_df)} consolidated rows")
        self.db.insert_grouped(transcript_data)
        logger.info("Successfully populated the `grouped` table in the Database")

    def _consolidate_consecutive(self, group_df: pd.DataFrame) -> list:
        consolidated = []
        current_rows = [group_df.iloc[0]]

        for i in range(1, len(group_df)):
            prev_time = self._to_datetime(current_rows[-1]['Broadcast Time'])
            curr_time = self._to_datetime(group_df.iloc[i]['Broadcast Time'])

            gap_ok = curr_time - prev_time <= timedelta(minutes=1)
            size_ok = len(current_rows) < GROUP_MAX_MINUTES

            if gap_ok and size_ok:
                current_rows.append(group_df.iloc[i])
            else:
                consolidated.append(self._merge_rows(current_rows))
                current_rows = [group_df.iloc[i]]

        consolidated.append(self._merge_rows(current_rows))
        return consolidated

    @staticmethod
    def _load_news_schedule(path: str) -> dict:
        sched_df = pd.read_csv(path)
        schedule = {}
        for _, row in sched_df.iterrows():
            key = (row['day'], row['channel'])
            start = pd.to_datetime(row['start']).time()
            end = pd.to_datetime(row['end']).time()
            schedule.setdefault(key, []).append((start, end))
        return schedule

    def _find_window(self, day_name: str, channel: str, broadcast_time) -> tuple | None:
        """Return the (start, end) news window the broadcast_time falls into, or None."""
        key = (day_name, channel)
        for start, end in self.schedule.get(key, []):
            if start <= broadcast_time <= end:
                return (start, end)
        return None

    @staticmethod
    def _generate_program_id(broadcast_date: str, channel_name: str,
                              window: tuple | None) -> str:
        if window is not None:
            start, end = window
            key = f"{broadcast_date}|{channel_name}|{start}|{end}"
        else:
            key = f"{broadcast_date}|{channel_name}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))

    @staticmethod
    def _generate_group_id(broadcast_date: str, channel_name: str,
                           broadcast_time: str, plain_text: str) -> str:
        key = f"{broadcast_date}|{channel_name}|{broadcast_time}|{plain_text}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))

    @staticmethod
    def _merge_rows(rows: list) -> dict:
        first = rows[0]
        plain_text = ' '.join(str(r['Plain Text']) for r in rows if pd.notna(r['Plain Text']))
        return {
            'Broadcast Time': first['Broadcast Time'],
            # Start time of the group's last 1-minute clip (a group holds up to
            # GROUP_MAX_MINUTES clips, fewer at a gap or the end of a slot).
            'Broadcast End Time': rows[-1]['Broadcast Time'],
            'Program Title': first['Program Title'],
            'Plain Text': plain_text
        }

    @staticmethod
    def _to_datetime(t) -> pd.Timestamp:
        if isinstance(t, pd.Timestamp):
            return t
        return pd.Timestamp.combine(pd.Timestamp.today().date(), t)
