import logging

import jieba


jieba.setLogLevel(logging.WARNING)


def words(text):
    return (word for word in jieba.cut(text) if any(character.isalnum() for character in word))
