#import "Catch.h"

NSString *CatchException(void (^block)(void)) {
  @try {
    block();
    return nil;
  } @catch (NSException *exception) {
    return [NSString stringWithFormat:@"%@: %@", exception.name, exception.reason ?: @""];
  } @catch (id other) {
    return [NSString stringWithFormat:@"%@", other];
  }
}
